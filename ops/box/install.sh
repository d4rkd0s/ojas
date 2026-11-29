#!/bin/bash
# SPDX-License-Identifier: CC0-1.0
# Install the unattended-operation pieces on the Ojas GPU box (run there with sudo rights).
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
sudo install -m 755 "$here/ojas-resume" /usr/local/bin/ojas-resume
sudo install -m 755 "$here/ojas-chain-done" /usr/local/bin/ojas-chain-done
sudo tee /etc/systemd/system/ojas-resume.service >/dev/null <<'EOF'
[Unit]
Description=Ojas: resume pending work on boot, else power off unless claimed
After=network-online.target
Wants=network-online.target
[Service]
Type=oneshot
ExecStart=/usr/local/bin/ojas-resume
SyslogIdentifier=ojas-resume
TimeoutStartSec=15min
[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable ojas-resume.service >/dev/null
echo "ojas-resume enabled; ojas-chain-done installed"
