execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env --unset=H3_DATA "${WAN22_TEST}"
  RESULT_VARIABLE result
  ERROR_VARIABLE error
  OUTPUT_VARIABLE output
)
if(NOT result STREQUAL "1" OR NOT error MATCHES "missing Wan 2.2 golden for sm_[0-9]+")
  message(FATAL_ERROR "Expected missing golden to fail (exit 1); got ${result}:\n${output}${error}")
endif()
