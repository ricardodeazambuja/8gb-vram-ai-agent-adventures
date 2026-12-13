#!/bin/sh
# Read-only hardware facts for the Qwen4 speed investigation (phase 1), run once as root via peekexec.
# Changes nothing: prints the RAM modules (type, speed, channels) and the Dell thermal mode the firmware uses.
echo "== dmidecode -t memory"
dmidecode -t memory | grep -E "^\s+(Size|Type|Speed|Configured Memory Speed|Locator|Bank Locator|Rank|Part Number|Manufacturer):"
echo "== smbios-thermal-ctl -i (supported thermal modes)"
smbios-thermal-ctl -i
echo "== smbios-thermal-ctl -g (current thermal mode)"
smbios-thermal-ctl -g
