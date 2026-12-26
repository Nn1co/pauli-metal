file(READ "${INPUT_FILE}" METAL_SRC)
file(WRITE "${OUTPUT_FILE}" "#pragma once\nnamespace pauli {\ninline constexpr const char* kPauliKernelsMetalSource = R\"PAULI_MSL(${METAL_SRC})PAULI_MSL\";\n}  // namespace pauli\n")
