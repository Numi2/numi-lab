file(SHA256 "${PROJECT_DIR}/towel.worldpack" world)
file(SHA256 "${PROJECT_DIR}/towel-fold.actions.f32" controls)
file(WRITE "${PROJECT_DIR}/towel-fold.sha256" "${world}\n${controls}\n")
