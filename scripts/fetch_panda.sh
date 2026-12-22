#!/usr/bin/env bash
# Download only the Franka Panda model that lang2act needs.
#
# lang2act pins the whole MuJoCo Menagerie (many robots, a very large download).
# We need one folder of it, so this makes a "sparse" checkout of exactly the
# commit lang2act pins. No file belonging to lang2act itself is changed.
set -euo pipefail
cd "$(dirname "$0")/.."

lang2act=third_party/lang2act
if [ ! -f "$lang2act/pyproject.toml" ]; then
    git submodule update --init "$lang2act"
fi

menagerie="$lang2act/third_party/mujoco_menagerie"
if [ -f "$menagerie/franka_emika_panda/panda.xml" ]; then
    echo "Panda model already present."
    exit 0
fi

commit=$(git -C "$lang2act" ls-tree HEAD third_party/mujoco_menagerie | awk '{print $3}')
mkdir -p "$menagerie"
git -C "$menagerie" init -q
git -C "$menagerie" remote add origin https://github.com/google-deepmind/mujoco_menagerie 2>/dev/null || true
git -C "$menagerie" sparse-checkout set franka_emika_panda
git -C "$menagerie" fetch -q --depth 1 --filter=blob:none origin "$commit"
git -C "$menagerie" checkout -q FETCH_HEAD
test -f "$menagerie/franka_emika_panda/panda.xml"
echo "Panda model ready (menagerie commit ${commit:0:7})."
