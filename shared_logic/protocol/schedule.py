import math
import random


def key_id(character):
    if len(character) == 1 and character.isascii() and character.isalpha():
        return ord(character.upper()) + 1
    if len(character) == 1 and character.isascii() and character.isdigit():
        return ord(character) + 1
    if character == ' ':
        return 33
    raise ValueError(f'Unsupported experimental character: {character!r}')


def key_character(code):
    if code == 33:
        return ' '
    if 49 <= code <= 58:
        return chr(code - 1)
    if 66 <= code <= 91:
        return chr(code - 1).lower()
    raise ValueError(f'Unsupported dataset key ID {code}')


def validate_events(events):
    if not events:
        raise ValueError('Schedule requires at least one key')
    held = {}
    boundaries = []
    
    for event in events:
        code = event['key']
        key_character(code)
        press, release = event['press_ms'], event['release_ms']
        if not math.isfinite(press) or not math.isfinite(release) or press < 0 or release <= press:
            raise ValueError('Schedule times must be finite, non-negative and ordered')
        boundaries.append((press, 1, code))
        boundaries.append((release, 0, code))
        
    for _, action, code in sorted(boundaries):
        if action:
            if code in held:
                raise ValueError(f'Overlapping presses of key {code}')
            held[code] = True
            if len(held) > 6:
                raise ValueError('HID reports support maximum six simultaneous keys')
        elif code not in held:
            raise ValueError(f'Key {code} released before press')
        else:
            del held[code]
            
    return events


def generate(text, profile, seed, mode):
    if not text or any(c != c.lower() for c in text):
        raise ValueError('Text must be nonempty lowercase')
        
    codes = [key_id(c) for c in text]
    rng = random.Random(seed)
    events = []
    previous_flight = 0.0
    
    for index, code in enumerate(codes):
        if mode == 'baseline':
            hold = max(10, min(math.expm1(rng.gauss(profile['mu_hold'], profile['sigma_hold'])), 200))
            flight = max(0, math.expm1(rng.gauss(profile['mu_flight'], profile['sigma_flight'])) - 500)
        elif mode == 'empirical':
            holds = profile['holds_by_key'].get(str(code), [])
            pair = f'{codes[index - 1]},{code}' if index else ''
            flights = profile['flights_by_pair'].get(pair, [])
            
            hold = rng.choice(holds if len(holds) >= 5 else profile['holds'])
            flight = rng.choice(flights if len(flights) >= 5 else profile['flights'])
        else:
            raise ValueError(f'Unknown mode: {mode}')
            
        if not math.isfinite(hold) or not math.isfinite(flight) or hold <= 0:
            raise ValueError('Invalid timing values in profile')
            
        if not events:
            press = 0.0
        else:
            previous = events[-1]
            gap = previous_flight if mode == 'baseline' else flight
            press = max(previous['press_ms'], previous['release_ms'] + gap)
            
            for event in events:
                if event['key'] == code:
                    press = max(press, event['release_ms'])
                    
            recent_releases = sorted(e['release_ms'] for e in events)
            if len(recent_releases) >= 6:
                press = max(press, recent_releases[-6])
                
        events.append({'key': code, 'press_ms': press, 'release_ms': press + hold})
        previous_flight = flight
        
    return validate_events(events)