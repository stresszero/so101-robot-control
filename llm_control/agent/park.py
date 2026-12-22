"""팔을 접어 내려놓고 토크를 끈다.  python -m agent.park"""

from .arm import READY, Arm

REST = {"shoulder_pan": 0.0, "shoulder_lift": -98.0, "elbow_flex": 93.0, "wrist_flex": 26.0, "wrist_roll": 0.0}

if __name__ == "__main__":
    arm = Arm()
    try:
        arm.connect()
        arm.ready()
        arm.move_joints(REST, speed=0.3)
        arm.disconnect(release=True)
        print("토크를 껐습니다.")
    finally:
        arm.disconnect()
