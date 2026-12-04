import time
import pyrealsense2 as rs

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.depth, 480, 270, rs.format.z16, 60)

pipeline.start(config)
ok = 0
timeouts = 0
start = time.time()

try:
    for _ in range(600):
        try:
            pipeline.wait_for_frames(200)
            ok += 1
        except RuntimeError as exc:
            timeouts += 1
            print("timeout:", exc)
finally:
    pipeline.stop()

print(f"frames={ok}, timeouts={timeouts}, elapsed={time.time() - start:.1f}s")
