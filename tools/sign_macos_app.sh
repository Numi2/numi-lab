#!/bin/sh
set -eu

if [ "$#" -ne 2 ]; then
    echo 'Usage: tools/sign_macos_app.sh STAGED_APP SIGNING_IDENTITY_OR_DASH' >&2
    exit 2
fi
app=$1
identity=$2
test -n "$identity"
test "$(/usr/libexec/PlistBuddy -c 'Print CFBundleIdentifier' "$app/Contents/Info.plist")" = com.numilab.mac

sign() {
    if [ "$identity" = "-" ]; then
        /usr/bin/codesign --force --sign - "$1"
    else
        /usr/bin/codesign --force --options runtime --timestamp --sign "$identity" "$1"
        /usr/bin/codesign --verify --strict -R='anchor apple generic and certificate leaf[field.1.2.840.113635.100.6.1.13] exists' "$1"
    fi
}

# Both directories contain flat native binaries, including dynamically loaded libraries.
for binary in "$app"/Contents/Frameworks/* "$app"/Contents/Helpers/*; do
    [ -f "$binary" ] && [ ! -L "$binary" ] || continue
    case "$(/usr/bin/file -b "$binary")" in
        Mach-O*) sign "$binary" ;;
    esac
done
sign "$app"
/usr/bin/codesign --verify --deep --strict "$app"
