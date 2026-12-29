# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""SGLang 1.x native page allocation: SGLang keeps its paged allocator and
kernels, kvcached supplies the page IDs. Older SGLang uses the elastic
allocators in ``kvcached.integration.sglang``."""
