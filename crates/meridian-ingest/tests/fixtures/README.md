# Test Fixtures

Place a short test video here named `test.mp4` to enable the integration tests.

Generate with FFmpeg:
```sh
ffmpeg -f lavfi -i testsrc2=size=640x360:rate=30 \
       -t 5 -c:v libx264 -pix_fmt yuv420p \
       tests/fixtures/test.mp4
```

The integration tests (`cargo test` in `meridian-ingest`) silently skip if this
file is not present.
