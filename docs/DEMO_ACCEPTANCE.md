# Controlled Solid-Box Reconstruction Demo Acceptance

## Definition of done

1. **Capture:** about eight multi-view images over an approximately 90-degree
   close-up arc, at least 60% adjacent overlap, and a known-size metric
   reference.
2. **Camera:** at least 8 of 10 held-out solid-box scenes pass the camera gate
   without whole-scene collapse or reversed trajectory.
3. **Shape:** occupancy IoU is at least 0.75; median dimension error is at most
   10%; no global distortion, severe ghosting, or large missing surfaces.
4. **Volume:** for solid, rotated, different-aspect, and stacked boxes, median
   relative volume error is at most 10% and p90 is at most 20%. Metric scale is
   mandatory.
5. **Demonstration:** every run produces GT/predicted geometry, camera
   trajectory, volume chart, failure gallery, and a rotatable GLB or point
   cloud.
6. **Reproducibility:** one command reruns a scene and stores input manifest,
   configuration, commit, command, logs, metrics, and visual artifacts.

## Current status

The synthetic v9 suite is not an acceptance pass.

- 4/4 attempted scenes reached metric-valid status;
- 3/4 passed the interim 15% volume preview;
- 1/4 passed provisional shape checks;
- volume-error median was 10.77%;
- volume-error p90 was 19.12%;
- occupancy-IoU median was 0.665.

The p90 volume number is below 20%, but the complete gate fails because the
median volume and shape criteria do not pass. The 15% preview milestone does
not replace the 10% formal gate.

## Evidence boundary

This is a controlled synthetic solid-box demo. It does not claim arbitrary
warehouse operation, real-world generalization, commercial readiness, hollow
object reconstruction, or fully automatic operation without capture control.
