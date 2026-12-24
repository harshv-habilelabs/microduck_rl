#!/bin/bash
# Run 4 again (12 mm lower, 0.75 s cycle, the same try three times) with one change: leg pressure 4.5 mm instead of 4. Stops itself at 15 deg.
exec "$(dirname "$0")/stomp_go.sh" 'stomp_t=0.75,stomp_push=4.5,stomp_crouch=12,stomp_repeat=3,stomp_guard=15' 'leg pressure 4.5 mm (was 4), 12 mm lower than G, 0.75 s cycle x3 same'
