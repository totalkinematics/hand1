#include "kinematics.h"

namespace hand1 {

float clamp_joint(int j, float deg) {
  const JointConfig &c = JOINTS[j];
  if (!(deg == deg)) return c.home;
  if (deg < c.lo) return c.lo;
  if (deg > c.hi) return c.hi;
  return deg;
}

float servo_deg(int j, float joint_deg, float trim_deg) {
  const JointConfig &c = JOINTS[j];
  const float mid = 0.5f * (c.lo + c.hi);
  const float s = 0.5f * SERVO_RANGE_DEG + (float)c.sign * (c.ratio * (clamp_joint(j, joint_deg) - mid) + trim_deg);
  if (!(s > 0.0f)) return 0.0f;
  if (s > SERVO_RANGE_DEG) return SERVO_RANGE_DEG;
  return s;
}

uint16_t pulse_us(float s) {
  if (!(s > 0.0f)) s = 0.0f;
  if (s > SERVO_RANGE_DEG) s = SERVO_RANGE_DEG;
  const float span = (float)(SERVO_PULSE_MAX_US - SERVO_PULSE_MIN_US);
  const float us = (float)SERVO_PULSE_MIN_US + span * (s / SERVO_RANGE_DEG);
  return (uint16_t)(us + 0.5f);
}

float coupled_deg(int j, float joint_deg) {
  switch (JOINTS[j].coupled) {
    case 1:
      return PIP_DIP_RATIO * clamp_joint(j, joint_deg);
    case 2:
      return THUMB_IP_RATIO * clamp_joint(j, joint_deg);
    default:
      return 0.0f;
  }
}

float approach(float from, float to, float max_step) {
  const float d = to - from;
  if (d > max_step) return from + max_step;
  if (d < -max_step) return from - max_step;
  return to;
}

}  // namespace hand1
