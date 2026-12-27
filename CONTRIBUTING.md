# Contributing to Taskmaster

Thank you for helping. You do not need a robot, a graphics card or a background in
robotics. A webcam helps, but most of the project can be tested without one.

## Good ways to help

- **Try it with your own webcam** and report what happened, also when it worked. This is the
  least tested part. [WEBCAM_CHECKLIST.md](WEBCAM_CHECKLIST.md) goes through it step by step.
- Report a bug, or something in the README that was unclear.
- Fix a bug. For anything bigger, please open an issue first, so that we can agree on it
  before you spend time on it.

## Set up

Fork and clone the repository, then follow [Install](README.md#install) in the README. All
commands below expect the environment to be active (`source .venv/bin/activate`).

## Make a change

1. Create a branch: `git switch -c short-description`.
2. Write a test that fails without your change, then make it pass.
3. Run the same checks as CI. The tests take a few minutes on a laptop:

   ```bash
   ruff check . && ruff format --check .
   pytest -n 3
   ```

4. Open a pull request against `main` that says what changed, why, and what you ran.

[How it works](README.md#how-it-works) has a table of what each file does. [PROGRESS.md](PROGRESS.md)
explains why things are the way they are.

## Rules of this project

- **Results are never invented.** Every number in the README comes from a logged run in
  `results/`. Do not edit numbers by hand; `taskmaster eval report` computes them.
- **Tests are not weakened to make them pass:** no skipping, no lower thresholds, no special
  cases for the test data. If a test is wrong, explain why in the pull request.
- **Say only what you saw work.** "Not tested on a real camera" is a good sentence.
- **Goal inference stays plain, readable code:** no language models, no paid services, and only
  small trained models whose weights a person can read. After installation everything runs
  offline, without a graphics card.
- **Do not edit `third_party/lang2act`.** It is a separate project, pinned to one version.
  Extend it from this repository instead.
- Python 3.10 or newer, type hints, and as few dependencies as possible.

## Pictures of your desk

Issues and pull requests are public. Before you post a webcam picture or screenshot, check
it for faces, papers, names and other open windows.

## License

By contributing you agree that your contribution is licensed under the
[Apache License 2.0](LICENSE), like the rest of the project.
