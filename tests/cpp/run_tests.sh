#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/../.." && pwd)"
test_build_dir="$(mktemp -d "${TMPDIR:-/tmp}/kvcached-cpp-tests.XXXXXX")"
trap 'rm -rf "${test_build_dir}"' EXIT

"${PYTHON:-python3}" "${script_dir}/test_physical_capacity_device.py" "${test_build_dir}"
"${PYTHON:-python3}" "${script_dir}/test_page_release_receipt.py" "${test_build_dir}"

"${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror -pthread -DKVCACHED_BUDGET_TESTING \
  -I"${repo_root}/csrc/inc" \
  "${repo_root}/csrc/gpu_budget.cpp" "${script_dir}/test_gpu_budget.cpp" \
  -o "${test_build_dir}/test_gpu_budget"

"${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror -pthread \
  -I"${repo_root}/csrc/inc" \
  "${repo_root}/csrc/gpu_budget.cpp" "${script_dir}/test_instance_control.cpp" \
  -o "${test_build_dir}/test_instance_control"
"${test_build_dir}/test_instance_control"
"${test_build_dir}/test_gpu_budget"

"${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror -pthread \
  -I"${repo_root}/csrc/inc" \
  "${repo_root}/csrc/gpu_budget.cpp" "${script_dir}/test_control_owner.cpp" \
  -Wl,--wrap=geteuid -Wl,--wrap=getegid -Wl,--wrap=getgroups \
  -o "${test_build_dir}/test_control_owner"
"${test_build_dir}/test_control_owner"

"${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror \
  -I"${repo_root}/csrc/inc" \
  "${script_dir}/test_math_utils.cpp" \
  -o "${test_build_dir}/test_math_utils"

"${test_build_dir}/test_math_utils"

"${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror \
  -I"${repo_root}/csrc/inc" \
  "${script_dir}/test_control_segment.cpp" \
  -o "${test_build_dir}/test_control_segment"
"${test_build_dir}/test_control_segment"

"${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror \
  -I"${repo_root}/csrc/inc" \
  "${script_dir}/test_unified_memory.cpp" \
  -o "${test_build_dir}/test_unified_memory"
"${test_build_dir}/test_unified_memory"

"${CXX:-c++}" -std=c++17 -Wall -Wextra -Werror \
  -I"${repo_root}/csrc/inc" "${script_dir}/test_exact_blocks.cpp" \
  -o "${test_build_dir}/test_exact_blocks"
"${test_build_dir}/test_exact_blocks"
