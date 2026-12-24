#!/bin/bash
# Run 3's waddle from a deeper squat (12 mm lower, hip motors 64 deg): 0.75 s cycle, push 4 mm, the same try three times. Stops itself at 15 deg.
exec "$(dirname "$0")/stomp_go.sh" 'stomp_t=0.75,stomp_push=4,stomp_crouch=12,stomp_repeat=3,stomp_guard=15' 'squat depth: 12 mm lower than G, 0.75 s cycle x3 same, push 4 mm'
