# Recorded task examples

`media/four_tasks.mp4` places four independent recordings in a 2x2 mosaic.
They start together on the video timeline; they were not physically performed
simultaneously. Each tile retains real elapsed time, and the final frame is
held after a shorter recording ends.

All MP4 files use the same 12 fps sampling based on original camera host
timestamps. The red-cube drawer example was selected for its naturally
stop-start motion. No clip is sped up or slowed down. No generative frames,
motion interpolation or audio are used.

Cube, cylinder and cuboid placement use the new collection's front external
camera. Their metadata identifies teleoperated demonstrations. Drawer closing
uses the old collection: its metadata says an external policy was the action
source, but does not establish which policy. These clips illustrate the tasks;
they are not attributed to DP3 or Ortho2Policy and do not substantiate the
80-trial success counts. `video_manifest.json` records the source categories,
durations and temporal processing without lab identifiers.
