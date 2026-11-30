# Contributing

## Before opening a change

- Keep the scope within controlled captures of solid, homogeneous boxes unless
  the proposal explicitly expands the claim boundary.
- Never use ground-truth masks, identities, dimensions, volumes, camera poses,
  or alignment scales as prediction inputs.
- Keep metric output fail-closed when camera or ArUco validation fails.
- Do not add checkpoints, virtual environments, restricted appearance assets,
  or large generated run artifacts.

## Pull requests

A pull request should include:

- the behavior changed;
- the evidence or test that exercises the change;
- any effect on camera-valid, metric-valid, volume-pass, or shape-pass status;
- asset provenance for new images; and
- the validation command and observed result.

Run the fast contract suite before opening a pull request:

```powershell
python -m pytest tests -q
```

## Result reporting

Report failed and excluded scenes. Do not remove attempted scenes from the
denominator. Distinguish synthetic acceptance evidence from real-world
generalization.

## License

Contributions are accepted under the repository license and must preserve the
upstream NAVER MASt3R/DUSt3R notices.
