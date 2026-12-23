# Microduck booth lines: suggestions to pick from and record

Each line is under 6 s at a relaxed speaking pace (about 2.5 words a second). Save each recording
as the file name shown, in `~/audio/` on the Radxa. duck_brain picks at random within a group and
never repeats the same line twice in a row.

The lines only state facts we know: a small walking robot, built by Habile Labs, that learned to
walk in a computer simulation and finds faces with its camera. Change anything the team wants to say
differently.

## hello_*: someone new comes within 2 m

| file | line | words | ~s |
|---|---|---|---|
| hello_1.wav | Hello! I'm Microduck. Come a little closer! | 7 | 3 |
| hello_2.wav | Oh, hi there! Welcome to Habile Labs! | 6 | 3 |
| hello_3.wav | Hey, I see you! I'm Microduck, a small walking robot. | 10 | 4 |
| hello_4.wav | Hi! Come and say hello. I don't bite! | 8 | 3 |
| hello_5.wav | Welcome! Give me a wave, I'm watching with my camera. | 10 | 4 |

## stay_*: the person in focus stayed 5 s within 1.5 m

| file | line | words | ~s |
|---|---|---|---|
| stay_1.wav | Nice to meet you! I'm Microduck, built by Habile Labs. | 10 | 4 |
| stay_2.wav | Before my first real step, I learned to walk in a computer simulation. | 13 | 5 |
| stay_3.wav | I find faces with my camera, and turn my head to look at you. | 14 | 5.5 |
| stay_4.wav | I'm small, but I'm learning new tricks every day. | 9 | 4 |
| stay_5.wav | Thanks for staying! Ask my team how I learned to walk. | 11 | 4.5 |

## chatter_*: nobody within 2 m for a few minutes

| file | line | words | ~s |
|---|---|---|---|
| chatter_1.wav | Hello everyone! I am Microduck, a small walking robot, built by Habile Labs. | 13 | 5.5 |
| chatter_2.wav | Psst! Over here! Come and meet a walking robot. | 9 | 4 |
| chatter_3.wav | Hello? Is anybody out there? | 5 | 2.5 |
| chatter_4.wav | I'm a robot duck. Quack! Come and say hi. | 9 | 3.5 |
| chatter_5.wav | Robots get lonely too, you know. Come and visit! | 9 | 4 |

`chatter_1` repeats the start of the team's existing intro, so the full intro can stay as a separate,
longer clip that the operator triggers.

## Recording notes

* Use the format the harness's `--say` path expects; ask the robot session (mono, 16-bit, 22.05 or 44.1 kHz is the usual safe choice).
* Bring every clip to the same loudness and keep about 0.2 s of silence at each end. Clips cut tight make the jaw start late.
* A booth is loud. A slightly higher, brighter voice and clear consonants carry better than more volume.
* To reword a line, keep it under about 14 words, or 6 s.
