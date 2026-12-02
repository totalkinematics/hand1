// hand1 joint-space to servo mapping and the open-loop state estimate (spec section 3, item 5).
// Hardware-free: compiled into the firmware and into the host tests.
#pragma once

#include <stdint.h>

#include "../config.h"

namespace hand1 {

// Clamp a joint-space angle (degrees) to the joint's limits from config.h (decisions E4).
// NaN maps to the joint's home angle.
float clamp_joint(int j, float deg);

// Servo horn angle, 0..SERVO_RANGE_DEG, for joint j with every joint at q[] (degrees) plus a calibration trim.
// The middle of the joint range maps to the servo centre. The ratio scales the joint angle
// (thumb rotation, 1.5 servo degrees per joint degree) and is always positive. A PIP's pair, and
// the thumb's J15 pair, also crosses the flex joint before it, so that joint's angle from its
// mid-range adds cross x its offset (decisions L5): the joint holds its angle while the one before it moves.
// The joint's sign then says which side of the centre the sum goes to (decisions E9): the
// spools do not all turn the same way. The trim is in servo degrees and is added before the
// sign, so a positive trim raises the joint's angle whichever way its servo turns.
float servo_deg(int j, const float q[NUM_JOINTS], float trim_deg);

// Servo pulse width in microseconds for a servo angle.
uint16_t pulse_us(float servo_deg);

// Angle of the passive joint coupled to j (DIP from PIP, thumb IP from thumb MCP), else 0.
float coupled_deg(int j, float joint_deg);

// Move `from` towards `to` by at most `max_step`. Used by the slew limit (decisions E5)
// and by the open-loop position estimate.
float approach(float from, float to, float max_step);

}  // namespace hand1
