#!/usr/bin/env bash
set -euo pipefail

# Hosted Ubuntu sources read this list; Azure DNS failures can stall apt for minutes.
printf '%s\n' 'https://archive.ubuntu.com/ubuntu/' 'https://security.ubuntu.com/ubuntu/' \
  | sudo tee /etc/apt/apt-mirrors.txt > /dev/null
