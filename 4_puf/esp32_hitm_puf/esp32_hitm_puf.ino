/*
 * ESP32-D0WD-V3 Weak SRAM-PUF Security Module (Etap 3 - HitM)
 * -----------------------------------------------------------------------------
 * - Weak SRAM-PUF: 330 B (2640 bitow) w pamieci RTC Slow SRAM (RTC_NOINIT_ATTR)
 * - Robust Fuzzy Extractor: Rep(5) + Extended Golay [24, 12, 8] (22 bloki = 264 bity)
 *   z ochrona integralnosci Helper Data (HMAC-SHA256) przed atakami HDMA.
 * - Granica zaufania: K_PUF, K_auth oraz K_ctrl nigdy nie opuszczaja ESP32 podczas
 *   normalnej pracy. Eksport K_PUF mozliwy wylacznie w fazie provisioning (ENROLL)
 *   przy fizycznym zwarciu pinu PROVISION_PIN do GND.
 * - Ochrona przed replay: scisla monotonicznosc numeru okna w komendzie RESYNC.
 * - Kompilacja: arduino-cli compile --fqbn esp32:esp32:esp32 4_puf/esp32_hitm_puf
 */

#include <Arduino.h>
#include <Preferences.h>
#include <stdint.h>
#include <string.h>
#include "mbedtls/md.h"

extern "C" {
#include "bootloader_random.h"
}

#if __has_include("esp_random.h")
#include "esp_random.h"
#else
#include "esp_system.h"
#endif

// =============================================================================
// STALE KONFIGURACYJNE (dostosuj do stanowiska sprzetowego)
// =============================================================================
static const char* DEVICE_ID = "esp32-hitm-01";

// Domyslnie UART0 przez mostek USB-UART (/dev/ttyUSB0 na Raspberry Pi).
// Ustaw USE_UART2 = true, aby podlaczyc ESP32 bezposrednio do GPIO UART RPi.
static const bool     USE_UART2        = false;
static const int      UART2_RX_PIN     = 16;
static const int      UART2_TX_PIN     = 17;
static const uint32_t UART_BAUD        = 115200;

// Fizyczny pin umozliwiajacy jednorazowa rejestracje (ENROLL) i odczyt RAW_PUF.
// Zwarcie GPIO4 do GND (lub zmiana na GPIO0 = przycisk BOOT) aktywuje provisioning.
static const int      PROVISION_PIN         = 4;
// Ustaw true TYLKO w testach laboratoryjnych bez zworki fizycznej; w wdrozeniu ZAWSZE false.
static const bool     ALLOW_SW_PROVISIONING = false;

static const uint16_t MAX_DELTA_MS_CAP = 120;
static const size_t   UART_LINE_MAX    = 1024;

// Parametry Robust Fuzzy Extractor: 22 bloki Golaya(24,12) x Rep(5) = 2640 b = 330 B
static constexpr size_t PUF_GOLAY_BLOCKS = 22;
static constexpr size_t PUF_REP_FACTOR   = 5;
static constexpr size_t PUF_RAW_BYTES    = 330;  // (22 * 24 * 5) / 8
static constexpr size_t PUF_SECRET_BYTES = 33;   // (22 * 12) / 8 = 264 bity
static constexpr size_t RFE_SALT_BYTES   = 16;
static constexpr size_t KEY_BYTES        = 32;

static const char* NVS_NAMESPACE  = "hitm_puf";
static const char* NVS_KEY_SALT   = "salt";
static const char* NVS_KEY_HELPER = "helper";
static const char* NVS_KEY_HDMAC  = "hdmac";

// =============================================================================
// NIEINICJALIZOWANY OBSZAR RTC SLOW SRAM (Weak SRAM-PUF)
// =============================================================================
RTC_NOINIT_ATTR uint8_t puf_sram[PUF_RAW_BYTES];

// Kopia robocza pobrana natychmiast na poczatku setup()
static uint8_t puf_snapshot[PUF_RAW_BYTES];

// Stan ulotny w RAM (nigdy nie zapisywany do Flash)
static uint8_t  g_k_puf[KEY_BYTES];
static bool     g_puf_ready = false;
static bool     g_enrolled  = false;
static char     g_puf_status[32] = "UNINITIALIZED";

static bool     g_session_active = false;
static char     g_session_id[65] = {0};
static uint32_t g_last_window_id = 0;
static uint8_t  g_k_auth[KEY_BYTES];
static uint8_t  g_k_ctrl[KEY_BYTES];

static HardwareSerial* g_uart = &Serial;
static Preferences     g_prefs;

// =============================================================================
// MACIERZ PARZYSTOSCI B DLA ROZSZERZONEGO KODU GOLAYA [24, 12, 8]
// Wlasnosci zweryfikowane wyczerpujaco: B^T = B, B^2 = I (GF(2)), d_min = 8.
// =============================================================================
static const uint16_t GOLAY_B[12] = {
    0xDC5, 0xEE2, 0xB71, 0xDB8, 0xADC, 0x96E,
    0x8B7, 0xC5B, 0xE2D, 0xF16, 0xB8B, 0x7FF
};

// =============================================================================
// FUNKCJE POMOCNICZE BEZPIECZENSTWA I KODOWANIA
// =============================================================================
static void secure_zero(void* ptr, size_t len) {
    volatile uint8_t* p = static_cast<volatile uint8_t*>(ptr);
    while (len--) {
        *p++ = 0;
    }
}

static bool ct_memcmp(const uint8_t* a, const uint8_t* b, size_t len) {
    uint8_t diff = 0;
    for (size_t i = 0; i < len; i++) {
        diff |= static_cast<uint8_t>(a[i] ^ b[i]);
    }
    return diff == 0;
}

static bool is_provisioning_allowed() {
    if (ALLOW_SW_PROVISIONING) {
        return true;
    }
    return digitalRead(PROVISION_PIN) == LOW;
}

static void bytes_to_hex(const uint8_t* in, size_t len, char* out) {
    static const char HEX_CHARS[] = "0123456789abcdef";
    for (size_t i = 0; i < len; i++) {
        out[2 * i]     = HEX_CHARS[(in[i] >> 4) & 0x0F];
        out[2 * i + 1] = HEX_CHARS[in[i] & 0x0F];
    }
    out[2 * len] = '\0';
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static bool hex_to_bytes(const char* hex, uint8_t* out, size_t expected_bytes) {
    if (strlen(hex) != expected_bytes * 2) {
        return false;
    }
    for (size_t i = 0; i < expected_bytes; i++) {
        int hi = hex_nibble(hex[2 * i]);
        int lo = hex_nibble(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return true;
}

// =============================================================================
// PRYMITYWY KRYPTOGRAFICZNE (RFC 2104 HMAC-SHA256 & RFC 5869 HKDF-SHA256)
// =============================================================================
static bool sha256_two_parts(const uint8_t* part1, size_t len1,
                             const uint8_t* part2, size_t len2,
                             uint8_t out[32]) {
    const mbedtls_md_info_t* md_info = mbedtls_md_info_from_type(MBEDTLS_MD_SHA256);
    if (!md_info) return false;

    mbedtls_md_context_t ctx;
    mbedtls_md_init(&ctx);
    bool ok = (mbedtls_md_setup(&ctx, md_info, 0) == 0) &&
              (mbedtls_md_starts(&ctx) == 0) &&
              (len1 == 0 || mbedtls_md_update(&ctx, part1, len1) == 0) &&
              (len2 == 0 || mbedtls_md_update(&ctx, part2, len2) == 0) &&
              (mbedtls_md_finish(&ctx, out) == 0);
    mbedtls_md_free(&ctx);
    return ok;
}

static bool hmac_sha256(const uint8_t* key, size_t key_len,
                        const uint8_t* msg, size_t msg_len,
                        uint8_t out[32]) {
    uint8_t key_block[64] = {0};
    if (key_len > sizeof(key_block)) {
        if (!sha256_two_parts(key, key_len, nullptr, 0, key_block)) {
            return false;
        }
    } else if (key_len > 0) {
        memcpy(key_block, key, key_len);
    }

    uint8_t ipad[64];
    uint8_t opad[64];
    for (size_t i = 0; i < 64; i++) {
        ipad[i] = static_cast<uint8_t>(key_block[i] ^ 0x36);
        opad[i] = static_cast<uint8_t>(key_block[i] ^ 0x5C);
    }

    uint8_t inner_hash[32];
    bool ok = sha256_two_parts(ipad, sizeof(ipad), msg, msg_len, inner_hash) &&
              sha256_two_parts(opad, sizeof(opad), inner_hash, sizeof(inner_hash), out);

    secure_zero(key_block, sizeof(key_block));
    secure_zero(ipad, sizeof(ipad));
    secure_zero(opad, sizeof(opad));
    secure_zero(inner_hash, sizeof(inner_hash));
    return ok;
}

static bool hkdf_extract(const uint8_t* salt, size_t salt_len,
                         const uint8_t* ikm, size_t ikm_len,
                         uint8_t prk[32]) {
    static const uint8_t ZERO_SALT[32] = {0};
    if (!salt || salt_len == 0) {
        return hmac_sha256(ZERO_SALT, sizeof(ZERO_SALT), ikm, ikm_len, prk);
    }
    return hmac_sha256(salt, salt_len, ikm, ikm_len, prk);
}

static bool hkdf_expand(const uint8_t prk[32],
                        const uint8_t* info, size_t info_len,
                        uint8_t* okm, size_t okm_len) {
    if (okm_len == 0 || okm_len > 255 * 32 || info_len > 64) return false;

    uint8_t t[32];
    uint8_t msg[32 + 64 + 1];
    size_t  t_len   = 0;
    size_t  pos     = 0;
    uint8_t counter = 1;
    bool    ok      = true;

    while (pos < okm_len) {
        size_t msg_len = 0;
        if (t_len > 0) {
            memcpy(msg, t, t_len);
            msg_len += t_len;
        }
        if (info_len > 0) {
            memcpy(msg + msg_len, info, info_len);
            msg_len += info_len;
        }
        msg[msg_len++] = counter;

        if (!hmac_sha256(prk, 32, msg, msg_len, t)) {
            ok = false;
            break;
        }
        t_len = 32;
        size_t take = (okm_len - pos < 32) ? (okm_len - pos) : 32;
        memcpy(okm + pos, t, take);
        pos += take;
        counter++;
    }

    secure_zero(t, sizeof(t));
    secure_zero(msg, sizeof(msg));
    return ok;
}

// =============================================================================
// KODEK ECC: KONKATENOWANY Rep(5) + EXTENDED GOLAY [24, 12, 8]
// =============================================================================
static inline uint8_t popcount12(uint16_t x) {
    return static_cast<uint8_t>(__builtin_popcount(x & 0x0FFF));
}

static uint16_t golay_mul_B(uint16_t v) {
    uint16_t out = 0;
    for (int i = 0; i < 12; i++) {
        if ((v >> i) & 1U) {
            out ^= GOLAY_B[i];
        }
    }
    return out;
}

static uint32_t golay_encode(uint16_t u12) {
    uint16_t data = u12 & 0x0FFF;
    uint16_t parity = golay_mul_B(data);
    return static_cast<uint32_t>(data) | (static_cast<uint32_t>(parity) << 12);
}

static bool golay_decode(uint32_t received24, uint16_t* out_u12) {
    uint16_t u_r = static_cast<uint16_t>(received24 & 0x0FFF);
    uint16_t p_r = static_cast<uint16_t>((received24 >> 12) & 0x0FFF);

    uint16_t s1 = golay_mul_B(u_r) ^ p_r;
    if (popcount12(s1) <= 3) {
        *out_u12 = u_r;
        return true;
    }
    for (int i = 0; i < 12; i++) {
        if (popcount12(s1 ^ GOLAY_B[i]) <= 2) {
            *out_u12 = static_cast<uint16_t>(u_r ^ (1U << i));
            return true;
        }
    }

    uint16_t s2 = golay_mul_B(s1);
    if (popcount12(s2) <= 3) {
        *out_u12 = static_cast<uint16_t>(u_r ^ s2);
        return true;
    }
    for (int i = 0; i < 12; i++) {
        if (popcount12(s2 ^ GOLAY_B[i]) <= 2) {
            *out_u12 = static_cast<uint16_t>(u_r ^ (s2 ^ GOLAY_B[i]));
            return true;
        }
    }
    return false; // Wykryto >= 4 bledy w bloku
}

static inline uint8_t get_bit(const uint8_t* buf, size_t bit_idx) {
    return (buf[bit_idx >> 3] >> (bit_idx & 7U)) & 1U;
}

static inline void set_bit(uint8_t* buf, size_t bit_idx, uint8_t val) {
    if (val) {
        buf[bit_idx >> 3] |= static_cast<uint8_t>(1U << (bit_idx & 7U));
    } else {
        buf[bit_idx >> 3] &= static_cast<uint8_t>(~(1U << (bit_idx & 7U)));
    }
}

static void ecc_encode_secret(const uint8_t secret[PUF_SECRET_BYTES],
                              uint8_t codeword_out[PUF_RAW_BYTES]) {
    memset(codeword_out, 0, PUF_RAW_BYTES);
    size_t bit_pos = 0;
    for (size_t blk = 0; blk < PUF_GOLAY_BLOCKS; blk++) {
        uint16_t u = 0;
        for (size_t b = 0; b < 12; b++) {
            u |= static_cast<uint16_t>(get_bit(secret, blk * 12 + b)) << b;
        }
        uint32_t cw = golay_encode(u);
        for (size_t cb = 0; cb < 24; cb++) {
            uint8_t bit_val = static_cast<uint8_t>((cw >> cb) & 1U);
            for (size_t rep = 0; rep < PUF_REP_FACTOR; rep++) {
                set_bit(codeword_out, bit_pos++, bit_val);
            }
        }
    }
}

static bool ecc_decode_secret(const uint8_t noisy_cw[PUF_RAW_BYTES],
                              uint8_t secret_out[PUF_SECRET_BYTES]) {
    memset(secret_out, 0, PUF_SECRET_BYTES);
    size_t bit_pos = 0;
    const uint8_t majority_thr = (PUF_REP_FACTOR / 2) + 1;

    for (size_t blk = 0; blk < PUF_GOLAY_BLOCKS; blk++) {
        uint32_t r = 0;
        for (size_t cb = 0; cb < 24; cb++) {
            uint8_t ones = 0;
            for (size_t rep = 0; rep < PUF_REP_FACTOR; rep++) {
                ones += get_bit(noisy_cw, bit_pos++);
            }
            if (ones >= majority_thr) {
                r |= (1UL << cb);
            }
        }
        uint16_t u = 0;
        if (!golay_decode(r, &u)) {
            secure_zero(secret_out, PUF_SECRET_BYTES);
            return false;
        }
        for (size_t b = 0; b < 12; b++) {
            set_bit(secret_out, blk * 12 + b, static_cast<uint8_t>((u >> b) & 1U));
        }
    }
    return true;
}

// =============================================================================
// ROBUST FUZZY EXTRACTOR (RFE) Z OCHRONA HDMA
// =============================================================================
static bool compute_hd_mac(const uint8_t k_hdmac[32],
                           const uint8_t salt[RFE_SALT_BYTES],
                           const uint8_t helper[PUF_RAW_BYTES],
                           uint8_t mac_out[32]) {
    static const char PREFIX[] = "HDMA-v1";
    static constexpr size_t PREFIX_LEN = 7;
    uint8_t buf[PREFIX_LEN + RFE_SALT_BYTES + PUF_RAW_BYTES];
    memcpy(buf, PREFIX, PREFIX_LEN);
    memcpy(buf + PREFIX_LEN, salt, RFE_SALT_BYTES);
    memcpy(buf + PREFIX_LEN + RFE_SALT_BYTES, helper, PUF_RAW_BYTES);
    bool ok = hmac_sha256(k_hdmac, 32, buf, sizeof(buf), mac_out);
    secure_zero(buf, sizeof(buf));
    return ok;
}

static bool rfe_reproduce_from_nvs() {
    g_puf_ready = false;
    secure_zero(g_k_puf, sizeof(g_k_puf));

    if (!g_prefs.begin(NVS_NAMESPACE, true)) {
        g_enrolled = false;
        strncpy(g_puf_status, "NOT_ENROLLED", sizeof(g_puf_status));
        return false;
    }

    size_t salt_len   = g_prefs.getBytesLength(NVS_KEY_SALT);
    size_t helper_len = g_prefs.getBytesLength(NVS_KEY_HELPER);
    size_t mac_len    = g_prefs.getBytesLength(NVS_KEY_HDMAC);

    if (salt_len != RFE_SALT_BYTES || helper_len != PUF_RAW_BYTES || mac_len != 32) {
        g_prefs.end();
        g_enrolled = false;
        strncpy(g_puf_status, "NOT_ENROLLED", sizeof(g_puf_status));
        return false;
    }

    uint8_t salt[RFE_SALT_BYTES];
    uint8_t helper[PUF_RAW_BYTES];
    uint8_t stored_mac[32];
    g_prefs.getBytes(NVS_KEY_SALT, salt, RFE_SALT_BYTES);
    g_prefs.getBytes(NVS_KEY_HELPER, helper, PUF_RAW_BYTES);
    g_prefs.getBytes(NVS_KEY_HDMAC, stored_mac, 32);
    g_prefs.end();
    g_enrolled = true;

    uint8_t noisy_cw[PUF_RAW_BYTES];
    for (size_t i = 0; i < PUF_RAW_BYTES; i++) {
        noisy_cw[i] = static_cast<uint8_t>(puf_snapshot[i] ^ helper[i]);
    }

    uint8_t secret[PUF_SECRET_BYTES];
    if (!ecc_decode_secret(noisy_cw, secret)) {
        secure_zero(noisy_cw, sizeof(noisy_cw));
        strncpy(g_puf_status, "ECC_DECODE_FAIL", sizeof(g_puf_status));
        return false;
    }
    secure_zero(noisy_cw, sizeof(noisy_cw));

    uint8_t prk[32];
    uint8_t k_hdmac[32];
    uint8_t expected_mac[32];
    bool crypto_ok =
        hkdf_extract(salt, RFE_SALT_BYTES, secret, PUF_SECRET_BYTES, prk) &&
        hkdf_expand(prk, reinterpret_cast<const uint8_t*>("hitm-rfe-hdmac-v1"), 17, k_hdmac, 32) &&
        compute_hd_mac(k_hdmac, salt, helper, expected_mac);

    if (!crypto_ok || !ct_memcmp(expected_mac, stored_mac, 32)) {
        secure_zero(secret, sizeof(secret));
        secure_zero(prk, sizeof(prk));
        secure_zero(k_hdmac, sizeof(k_hdmac));
        secure_zero(expected_mac, sizeof(expected_mac));
        strncpy(g_puf_status, "HDMA_MAC_FAIL", sizeof(g_puf_status));
        return false;
    }

    bool kpuf_ok = hkdf_expand(
        prk, reinterpret_cast<const uint8_t*>("hitm-rfe-kpuf-v1"), 16, g_k_puf, KEY_BYTES
    );

    secure_zero(secret, sizeof(secret));
    secure_zero(prk, sizeof(prk));
    secure_zero(k_hdmac, sizeof(k_hdmac));
    secure_zero(expected_mac, sizeof(expected_mac));

    if (!kpuf_ok) {
        secure_zero(g_k_puf, sizeof(g_k_puf));
        strncpy(g_puf_status, "KDF_FAIL", sizeof(g_puf_status));
        return false;
    }

    g_puf_ready = true;
    strncpy(g_puf_status, "READY", sizeof(g_puf_status));
    return true;
}

static bool rfe_enroll_new(uint8_t k_puf_export[KEY_BYTES]) {
    uint8_t secret[PUF_SECRET_BYTES];
    uint8_t salt[RFE_SALT_BYTES];
    uint8_t codeword[PUF_RAW_BYTES];
    uint8_t helper[PUF_RAW_BYTES];
    uint8_t prk[32];
    uint8_t k_hdmac[32];
    uint8_t hd_mac[32];

    // Aktywacja sprzetowego TRNG (SAR ADC) na czas generowania sekretu i soli
    bootloader_random_enable();
    esp_fill_random(secret, sizeof(secret));
    esp_fill_random(salt, sizeof(salt));
    bootloader_random_disable();

    ecc_encode_secret(secret, codeword);
    for (size_t i = 0; i < PUF_RAW_BYTES; i++) {
        helper[i] = static_cast<uint8_t>(puf_snapshot[i] ^ codeword[i]);
    }
    secure_zero(codeword, sizeof(codeword));

    bool ok =
        hkdf_extract(salt, RFE_SALT_BYTES, secret, PUF_SECRET_BYTES, prk) &&
        hkdf_expand(prk, reinterpret_cast<const uint8_t*>("hitm-rfe-hdmac-v1"), 17, k_hdmac, 32) &&
        hkdf_expand(prk, reinterpret_cast<const uint8_t*>("hitm-rfe-kpuf-v1"), 16, k_puf_export, KEY_BYTES) &&
        compute_hd_mac(k_hdmac, salt, helper, hd_mac);

    secure_zero(secret, sizeof(secret));
    secure_zero(prk, sizeof(prk));
    secure_zero(k_hdmac, sizeof(k_hdmac));

    if (!ok) {
        secure_zero(k_puf_export, KEY_BYTES);
        return false;
    }

    // Zapis WYLACZNIE publicznych danych pomocniczych do NVS Flash
    if (!g_prefs.begin(NVS_NAMESPACE, false)) {
        secure_zero(k_puf_export, KEY_BYTES);
        return false;
    }
    bool saved =
        (g_prefs.putBytes(NVS_KEY_SALT, salt, RFE_SALT_BYTES) == RFE_SALT_BYTES) &&
        (g_prefs.putBytes(NVS_KEY_HELPER, helper, PUF_RAW_BYTES) == PUF_RAW_BYTES) &&
        (g_prefs.putBytes(NVS_KEY_HDMAC, hd_mac, 32) == 32);
    g_prefs.end();

    if (!saved) {
        secure_zero(k_puf_export, KEY_BYTES);
        return false;
    }

    // Natychmiastowa weryfikacja pelnego cyklu odtwarzania
    return rfe_reproduce_from_nvs();
}

// =============================================================================
// MINIMALISTYCZNY PARSER JSON (bez alokacji na stercie i zewnetrznych bibliotek)
// =============================================================================
static bool json_get_string(const char* json, const char* key, char* out, size_t out_size) {
    char pattern[48];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char* pos = strstr(json, pattern);
    if (!pos) return false;
    pos += strlen(pattern);
    while (*pos == ' ' || *pos == '\t') pos++;
    if (*pos != ':') return false;
    pos++;
    while (*pos == ' ' || *pos == '\t') pos++;
    if (*pos != '"') return false;
    pos++;
    size_t idx = 0;
    while (*pos && *pos != '"' && idx + 1 < out_size) {
        if (*pos == '\\' && *(pos + 1)) pos++;
        out[idx++] = *pos++;
    }
    if (*pos != '"') return false;
    out[idx] = '\0';
    return true;
}

static bool json_get_uint32(const char* json, const char* key, uint32_t* out_val) {
    char pattern[48];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char* pos = strstr(json, pattern);
    if (!pos) return false;
    pos += strlen(pattern);
    while (*pos == ' ' || *pos == '\t') pos++;
    if (*pos != ':') return false;
    pos++;
    while (*pos == ' ' || *pos == '\t') pos++;
    if (*pos < '0' || *pos > '9') return false;
    char* endptr = nullptr;
    unsigned long v = strtoul(pos, &endptr, 10);
    if (endptr == pos) return false;
    *out_val = static_cast<uint32_t>(v);
    return true;
}

static void send_error(const char* code, const char* detail) {
    g_uart->print("{\"type\":\"ERROR\",\"code\":\"");
    g_uart->print(code);
    g_uart->print("\",\"detail\":\"");
    g_uart->print(detail);
    g_uart->println("\"}");
}

static void clear_active_session() {
    g_session_active = false;
    g_last_window_id = 0;
    memset(g_session_id, 0, sizeof(g_session_id));
    secure_zero(g_k_auth, sizeof(g_k_auth));
    secure_zero(g_k_ctrl, sizeof(g_k_ctrl));
}

// =============================================================================
// OBSLUGA KOMEND PROTOKOLU UART
// =============================================================================
static void handle_command(const char* line) {
    char cmd[32] = {0};
    if (!json_get_string(line, "type", cmd, sizeof(cmd))) {
        send_error("BAD_JSON", "Missing type field");
        return;
    }

    if (strcmp(cmd, "PING") == 0) {
        g_uart->print("{\"type\":\"PONG\",\"device_id\":\"");
        g_uart->print(DEVICE_ID);
        g_uart->println("\"}");
        return;
    }

    if (strcmp(cmd, "STATUS") == 0) {
        g_uart->print("{\"type\":\"STATUS_OK\",\"device_id\":\"");
        g_uart->print(DEVICE_ID);
        g_uart->print("\",\"enrolled\":");
        g_uart->print(g_enrolled ? "true" : "false");
        g_uart->print(",\"puf_ready\":");
        g_uart->print(g_puf_ready ? "true" : "false");
        g_uart->print(",\"puf_status\":\"");
        g_uart->print(g_puf_status);
        g_uart->print("\",\"session_active\":");
        g_uart->print(g_session_active ? "true" : "false");
        g_uart->print(",\"provisioning_pin_active\":");
        g_uart->print(is_provisioning_allowed() ? "true" : "false");
        g_uart->println("}");
        return;
    }

    // Komenda diagnostyczna zgodna z prototypem (tylko przy zwartym pinie provisioning)
    if (strcmp(cmd, "RAW_PUF") == 0) {
        if (!is_provisioning_allowed()) {
            send_error("FORBIDDEN", "Provisioning pin must be LOW for RAW_PUF");
            return;
        }
        g_uart->print("PUF_DATA:");
        for (size_t i = 0; i < PUF_RAW_BYTES; i++) {
            if (puf_snapshot[i] < 16) g_uart->print('0');
            g_uart->print(puf_snapshot[i], HEX);
        }
        g_uart->println();
        return;
    }

    if (strcmp(cmd, "ENROLL") == 0) {
        if (!is_provisioning_allowed()) {
            send_error("FORBIDDEN", "Connect PROVISION_PIN to GND for trusted enrollment");
            return;
        }
        uint8_t k_puf_once[KEY_BYTES];
        if (!rfe_enroll_new(k_puf_once)) {
            send_error("ENROLL_FAILED", "RFE enrollment or verification failed");
            return;
        }
        char kpuf_hex[KEY_BYTES * 2 + 1];
        bytes_to_hex(k_puf_once, KEY_BYTES, kpuf_hex);
        secure_zero(k_puf_once, sizeof(k_puf_once));

        g_uart->print("{\"type\":\"ENROLL_OK\",\"device_id\":\"");
        g_uart->print(DEVICE_ID);
        g_uart->print("\",\"k_puf\":\"");
        g_uart->print(kpuf_hex);
        g_uart->println("\"}");
        secure_zero(kpuf_hex, sizeof(kpuf_hex));
        return;
    }

    if (strcmp(cmd, "DERIVE") == 0) {
        if (!g_puf_ready) {
            send_error("PUF_NOT_READY", g_puf_status);
            return;
        }
        char session_id[65] = {0};
        char nonce_hex[33]  = {0};
        uint32_t delta_max_ms = 0;

        if (!json_get_string(line, "session_id", session_id, sizeof(session_id)) ||
            !json_get_string(line, "nonce", nonce_hex, sizeof(nonce_hex)) ||
            !json_get_uint32(line, "delta_max_ms", &delta_max_ms)) {
            send_error("BAD_PARAMS", "DERIVE requires session_id, nonce (32 hex), delta_max_ms");
            return;
        }
        if (delta_max_ms > MAX_DELTA_MS_CAP) {
            send_error("DELTA_OUT_OF_RANGE", "delta_max_ms exceeds device safety cap");
            return;
        }

        uint8_t nonce[16];
        if (!hex_to_bytes(nonce_hex, nonce, sizeof(nonce))) {
            send_error("BAD_NONCE", "nonce must be 32 hex chars");
            return;
        }
        char nonce_lower[33];
        bytes_to_hex(nonce, sizeof(nonce), nonce_lower);

        clear_active_session();

        uint8_t prk[32];
        uint8_t k_mask[KEY_BYTES];
        bool ok =
            hkdf_extract(nonce, sizeof(nonce), g_k_puf, KEY_BYTES, prk) &&
            hkdf_expand(prk, reinterpret_cast<const uint8_t*>("hitm-mask-v1"), 12, k_mask, KEY_BYTES) &&
            hkdf_expand(prk, reinterpret_cast<const uint8_t*>("hitm-auth-v1"), 12, g_k_auth, KEY_BYTES) &&
            hkdf_expand(prk, reinterpret_cast<const uint8_t*>("hitm-ctrl-v1"), 12, g_k_ctrl, KEY_BYTES);
        secure_zero(prk, sizeof(prk));

        if (!ok) {
            secure_zero(k_mask, sizeof(k_mask));
            clear_active_session();
            send_error("KDF_ERROR", "Session key derivation failed");
            return;
        }

        char msg[256];
        int msg_len = snprintf(
            msg, sizeof(msg),
            "HANDSHAKE-ACK-v1|%s|%s|%s|%lu",
            DEVICE_ID, session_id, nonce_lower, static_cast<unsigned long>(delta_max_ms)
        );

        uint8_t tag[32];
        if (msg_len <= 0 || static_cast<size_t>(msg_len) >= sizeof(msg) ||
            !hmac_sha256(g_k_auth, KEY_BYTES, reinterpret_cast<const uint8_t*>(msg), msg_len, tag)) {
            secure_zero(k_mask, sizeof(k_mask));
            clear_active_session();
            send_error("HMAC_ERROR", "Failed to compute handshake tag");
            return;
        }

        strncpy(g_session_id, session_id, sizeof(g_session_id) - 1);
        g_session_active = true;
        g_last_window_id = 0;

        char k_mask_hex[KEY_BYTES * 2 + 1];
        char tag_hex[65];
        bytes_to_hex(k_mask, KEY_BYTES, k_mask_hex);
        bytes_to_hex(tag, sizeof(tag), tag_hex);
        secure_zero(k_mask, sizeof(k_mask));

        g_uart->print("{\"type\":\"DERIVE_OK\",\"device_id\":\"");
        g_uart->print(DEVICE_ID);
        g_uart->print("\",\"session_id\":\"");
        g_uart->print(session_id);
        g_uart->print("\",\"nonce\":\"");
        g_uart->print(nonce_lower);
        g_uart->print("\",\"delta_max_ms\":");
        g_uart->print(delta_max_ms);
        g_uart->print(",\"hmac\":\"");
        g_uart->print(tag_hex);
        g_uart->print("\",\"k_mask\":\"");
        g_uart->print(k_mask_hex);
        g_uart->println("\"}");

        secure_zero(k_mask_hex, sizeof(k_mask_hex));
        return;
    }

    if (strcmp(cmd, "RESYNC") == 0) {
        if (!g_session_active) {
            send_error("NO_SESSION", "Cannot resync without active session");
            return;
        }
        char session_id[65]   = {0};
        char req_hmac_hex[65] = {0};
        uint32_t window_id    = 0;
        uint32_t event_index  = 0;

        if (!json_get_string(line, "session_id", session_id, sizeof(session_id)) ||
            !json_get_string(line, "hmac", req_hmac_hex, sizeof(req_hmac_hex)) ||
            !json_get_uint32(line, "window_id", &window_id) ||
            !json_get_uint32(line, "event_index", &event_index)) {
            send_error("BAD_PARAMS", "RESYNC requires session_id, window_id, event_index, hmac");
            return;
        }
        if (strcmp(session_id, g_session_id) != 0) {
            send_error("SESSION_MISMATCH", "Session ID does not match active session");
            return;
        }
        if (window_id <= g_last_window_id) {
            send_error("REPLAY_DETECTED", "window_id must strictly increase within session");
            return;
        }

        uint8_t req_mac[32];
        if (!hex_to_bytes(req_hmac_hex, req_mac, 32)) {
            send_error("BAD_HMAC", "Invalid HMAC hex");
            return;
        }

        char req_msg[256];
        int req_len = snprintf(
            req_msg, sizeof(req_msg),
            "RESYNC-REQ-v1|%s|%s|%lu|%lu",
            DEVICE_ID, session_id,
            static_cast<unsigned long>(window_id),
            static_cast<unsigned long>(event_index)
        );
        uint8_t expected_req_mac[32];
        if (req_len <= 0 ||
            !hmac_sha256(g_k_ctrl, KEY_BYTES, reinterpret_cast<const uint8_t*>(req_msg), req_len, expected_req_mac) ||
            !ct_memcmp(req_mac, expected_req_mac, 32)) {
            send_error("AUTH_FAILED", "Invalid server RESYNC HMAC");
            return;
        }

        g_last_window_id = window_id;

        char ack_msg[256];
        int ack_len = snprintf(
            ack_msg, sizeof(ack_msg),
            "RESYNC-ACK-v1|%s|%s|%lu|%lu",
            DEVICE_ID, session_id,
            static_cast<unsigned long>(window_id),
            static_cast<unsigned long>(event_index)
        );
        uint8_t ack_mac[32];
        hmac_sha256(g_k_ctrl, KEY_BYTES, reinterpret_cast<const uint8_t*>(ack_msg), ack_len, ack_mac);
        char ack_hex[65];
        bytes_to_hex(ack_mac, 32, ack_hex);

        g_uart->print("{\"type\":\"RESYNC_OK\",\"device_id\":\"");
        g_uart->print(DEVICE_ID);
        g_uart->print("\",\"session_id\":\"");
        g_uart->print(session_id);
        g_uart->print("\",\"window_id\":");
        g_uart->print(window_id);
        g_uart->print(",\"event_index\":");
        g_uart->print(event_index);
        g_uart->print(",\"hmac\":\"");
        g_uart->print(ack_hex);
        g_uart->println("\"}");
        return;
    }

    if (strcmp(cmd, "END_SESSION") == 0) {
        clear_active_session();
        g_uart->println("{\"type\":\"END_SESSION_OK\"}");
        return;
    }

    send_error("UNKNOWN_CMD", cmd);
}

// =============================================================================
// ARDUINO LIFECYCLE
// =============================================================================
void setup() {
    // 1. Natychmiastowe przechwycenie surowego stanu Weak SRAM-PUF
    memcpy(puf_snapshot, puf_sram, PUF_RAW_BYTES);

    // 2. Konfiguracja pinu provisioning (INPUT_PULLUP: zwarcie do GND = aktywne)
    pinMode(PROVISION_PIN, INPUT_PULLUP);

    // 3. Inicjalizacja interfejsu UART
    if (USE_UART2) {
        Serial2.begin(UART_BAUD, SERIAL_8N1, UART2_RX_PIN, UART2_TX_PIN);
        g_uart = &Serial2;
    } else {
        Serial.begin(UART_BAUD);
        g_uart = &Serial;
    }
    delay(300);

    // 4. Odtworzenie klucza K_PUF w pamieci ulotnej przez Robust Fuzzy Extractor
    rfe_reproduce_from_nvs();

    g_uart->print("{\"type\":\"BOOT\",\"device_id\":\"");
    g_uart->print(DEVICE_ID);
    g_uart->print("\",\"puf_status\":\"");
    g_uart->print(g_puf_status);
    g_uart->println("\"}");
}

void loop() {
    static char   line_buf[UART_LINE_MAX];
    static size_t line_pos = 0;

    while (g_uart->available() > 0) {
        int ch = g_uart->read();
        if (ch < 0) break;
        if (ch == '\r') continue;

        if (ch == '\n') {
            line_buf[line_pos] = '\0';
            if (line_pos > 0) {
                handle_command(line_buf);
            }
            line_pos = 0;
        } else if (line_pos + 1 < sizeof(line_buf)) {
            line_buf[line_pos++] = static_cast<char>(ch);
        } else {
            line_pos = 0;
            send_error("LINE_TOO_LONG", "Exceeded 1024 byte frame limit");
        }
    }
}