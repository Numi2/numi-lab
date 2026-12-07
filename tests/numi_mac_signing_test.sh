#!/bin/sh
set -eu
repo=$(CDPATH= cd "$(dirname "$0")/.." && pwd -P)
work=$(mktemp -d "${TMPDIR:-/tmp}/numi-signing.XXXXXX")
trap 'rm -rf "$work"' EXIT
app="$work/Numi Lab.app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Helpers" "$app/Contents/Frameworks"
plist="$app/Contents/Info.plist"
plutil -create xml1 "$plist"
plutil -insert CFBundleIdentifier -string com.numilab.mac "$plist"
plutil -insert CFBundleExecutable -string main "$plist"
plutil -insert CFBundlePackageType -string APPL "$plist"
printf '%s\n' 'int main(void) { return 0; }' > "$work/main.c"
xcrun clang "$work/main.c" -o "$app/Contents/MacOS/main"
extra="$app/Contents/Helpers/another solver"
library="$app/Contents/Frameworks/libfixture.dylib"
cp "$app/Contents/MacOS/main" "$extra"
xcrun clang -dynamiclib "$work/main.c" -o "$library"
chmod 644 "$library"
for binary in "$extra" "$library"; do
    codesign --remove-signature "$binary"
    if codesign --verify "$binary" 2>/dev/null; then
        echo "Expected unsigned input at $binary" >&2
        exit 1
    fi
done
ln -s libfixture.dylib "$app/Contents/Frameworks/libalias.dylib"
"$repo/tools/sign_macos_app.sh" "$app" -
test "$(readlink "$app/Contents/Frameworks/libalias.dylib")" = libfixture.dylib
codesign --verify --strict "$extra"
codesign --verify --strict "$library"
codesign --verify --deep --strict "$app"
