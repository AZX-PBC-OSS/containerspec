# Changelog

## [0.9.0](https://github.com/AZX-PBC-OSS/containerspec/compare/v0.8.1...v0.9.0) (2026-12-15)


### Features

* **layers,pins:** add store_dir to pnpm_install_lockfile() and match_dockerfile_pin() ([#136](https://github.com/AZX-PBC-OSS/containerspec/issues/136)) ([1606dd8](https://github.com/AZX-PBC-OSS/containerspec/commit/1606dd8035b456b913a9b623e6dab5682cffdadf))
* **layers,renderers:** add SystemUpdate cache controls and named USER switching ([#143](https://github.com/AZX-PBC-OSS/containerspec/issues/143)) ([9bbfa4e](https://github.com/AZX-PBC-OSS/containerspec/commit/9bbfa4eeaf729542a1a94d40e645d2d5b354b4bb))
* **pnpm,pins:** derive pnpm_setup() version from package.json, quiet npm bootstrap, and add strict pin validation ([#140](https://github.com/AZX-PBC-OSS/containerspec/issues/140)) ([c1f47b3](https://github.com/AZX-PBC-OSS/containerspec/commit/c1f47b3c971443a6ec4b7b2b19e1fc39a0b8df6a))
* **spec,graph,renderers:** add global pre-FROM ARGs, expandable COPY --from sources, and presentation-only comments ([#144](https://github.com/AZX-PBC-OSS/containerspec/issues/144)) ([0ca64b9](https://github.com/AZX-PBC-OSS/containerspec/commit/0ca64b96b7faebcb2586ed8756e06c99238876d1))
* **spec,renderers:** add disk-free hash_copies=False mode and pnpm metadata cache mount ([#145](https://github.com/AZX-PBC-OSS/containerspec/issues/145)) ([6b1d3a7](https://github.com/AZX-PBC-OSS/containerspec/commit/6b1d3a7aebde636fe64ad1cd22a6c37b3136392a))
* **staging,copy:** expand glob sources for auto-hashed copy(..., parents=True) ([#142](https://github.com/AZX-PBC-OSS/containerspec/issues/142)) ([786a3d8](https://github.com/AZX-PBC-OSS/containerspec/commit/786a3d8e906870e6c738703b0aeeab781879c789))
* **targets,backends:** add extra_tags parity to RegistryTarget ([#139](https://github.com/AZX-PBC-OSS/containerspec/issues/139)) ([481c4d9](https://github.com/AZX-PBC-OSS/containerspec/commit/481c4d949e8c650b49f492168897081a9be980de))
* **targets,build:** expose PushedImage media_type with single-manifest guard and defer Docker client init ([#138](https://github.com/AZX-PBC-OSS/containerspec/issues/138)) ([2d1b603](https://github.com/AZX-PBC-OSS/containerspec/commit/2d1b6038b720df052e2ccca5752efcecb56aac60))

## [0.8.1](https://github.com/AZX-PBC-OSS/containerspec/compare/v0.8.0...v0.8.1) (2026-12-13)


### Bug Fixes

* harden symlink containment, apk cache mount, sequence validation, and staging layout ([#120](https://github.com/AZX-PBC-OSS/containerspec/issues/120)) ([c606d31](https://github.com/AZX-PBC-OSS/containerspec/commit/c606d3163b360b50dcbaec03336e3c318adf95a2))


### Documentation

* **pins:** use untagged build target in load_dockerfile_pins example ([c42e543](https://github.com/AZX-PBC-OSS/containerspec/commit/c42e543ed3ed8f7826a57ee325ac24596aad7dca))

## [0.8.0](https://github.com/AZX-PBC-OSS/containerspec/compare/v0.7.0...v0.8.0) (2026-12-13)


### Features

* **layers,renderers:** add no_cache option to uv_sync() ([#111](https://github.com/AZX-PBC-OSS/containerspec/issues/111)) ([8eb914f](https://github.com/AZX-PBC-OSS/containerspec/commit/8eb914f7f387e70e14863f78a8e0e08d4646a09a))
* **layers,staging,renderers:** support COPY --parents for parent-preserving copies ([#115](https://github.com/AZX-PBC-OSS/containerspec/issues/115)) ([4910f32](https://github.com/AZX-PBC-OSS/containerspec/commit/4910f32db083f2971edcc706e50e16e9b8b24c66))
* **packages,renderers:** support uv_sync workspace selection and mount BuildKit .npm cache ([#114](https://github.com/AZX-PBC-OSS/containerspec/issues/114)) ([70e5b02](https://github.com/AZX-PBC-OSS/containerspec/commit/70e5b02add9a10f4f890dfeb7402a158b34c550f))
* **spec,graph:** add DockerfileSpec multi-target composition and reachable-stage target_stage scoping ([#118](https://github.com/AZX-PBC-OSS/containerspec/issues/118)) ([14704f2](https://github.com/AZX-PBC-OSS/containerspec/commit/14704f245c9aaf83d5d18c21115fd0345108d105))
* **targets,build:** add tag, extra_tags, and attach_spec_label parity to DockerTarget ([#117](https://github.com/AZX-PBC-OSS/containerspec/issues/117)) ([5e73271](https://github.com/AZX-PBC-OSS/containerspec/commit/5e732719473ff36ee1548c773aeb118b6bd49440))


### Bug Fixes

* **validation:** reject URLs with embedded credentials in validate_package() ([#113](https://github.com/AZX-PBC-OSS/containerspec/issues/113)) ([c4d2619](https://github.com/AZX-PBC-OSS/containerspec/commit/c4d26198c256bf41508fb53aedfa2cb3b1cff58b))

## [0.7.0](https://github.com/AZX-PBC-OSS/containerspec/compare/v0.6.0...v0.7.0) (2026-12-12)


### Features

* **backends,build:** support target_stage, no_cache, and no_cache_filter in build() and backends ([#90](https://github.com/AZX-PBC-OSS/containerspec/issues/90)) ([70d7079](https://github.com/AZX-PBC-OSS/containerspec/commit/70d7079ec14966f869002b245f2842a8d90409bf))
* **backends,targets:** add RegistryTarget push and BuildKit attestation controls ([#94](https://github.com/AZX-PBC-OSS/containerspec/issues/94)) ([88293c0](https://github.com/AZX-PBC-OSS/containerspec/commit/88293c01a19941ec9439e0d296f36d16d2c0f6c7))
* **digests,build:** add Dockerfile digest-pin loader and repo-relative staging for BuildKit cache sharing ([#97](https://github.com/AZX-PBC-OSS/containerspec/issues/97)) ([d8c45f0](https://github.com/AZX-PBC-OSS/containerspec/commit/d8c45f000b62849fc8a51affd517423809297522))
* **layers,renderers:** add BindMount, reject raw --mount flags, and annotate mounted RUN layers ([#95](https://github.com/AZX-PBC-OSS/containerspec/issues/95)) ([1e4c683](https://github.com/AZX-PBC-OSS/containerspec/commit/1e4c683ae747e6c76c791e17c548f7cab780fe8e))
* **packages:** add lockfile-driven uv_sync, pnpm_setup, and pnpm_install_lockfile layers ([#96](https://github.com/AZX-PBC-OSS/containerspec/issues/96)) ([2c34975](https://github.com/AZX-PBC-OSS/containerspec/commit/2c3497525f46d106ee434e36cc5431616f0e82c2))
* **spec,layers,renderers:** add Stopsignal, Shell, RunScript, and to_dockerfile formatting options ([#93](https://github.com/AZX-PBC-OSS/containerspec/issues/93)) ([b70e3a4](https://github.com/AZX-PBC-OSS/containerspec/commit/b70e3a4a157c27798cd7b343c49fe7a2a8e9e15c))
* **spec,renderers,distros:** support user(on_conflict='reuse') and system=True accounts ([#91](https://github.com/AZX-PBC-OSS/containerspec/issues/91)) ([2a998fa](https://github.com/AZX-PBC-OSS/containerspec/commit/2a998faecf12889070cef7acfd775d497fb7eadf))


### Bug Fixes

* **renderers,staging,spec:** switch apt_update to upgrade, anchor literal-! dockerignore rules, and validate StageSpec boundaries ([#88](https://github.com/AZX-PBC-OSS/containerspec/issues/88)) ([8cc3dbf](https://github.com/AZX-PBC-OSS/containerspec/commit/8cc3dbf522de8dab1ed91e2b7aa5c14d09f5197b))

## [0.6.0](https://github.com/AZX-PBC-OSS/containerspec/compare/v0.5.1...v0.6.0) (2026-12-11)


### Features

* **build,backends:** support build_args, platform, resolved_digests, syntax, pull, external caches, and cache-hit reporting ([#73](https://github.com/AZX-PBC-OSS/containerspec/issues/73)) ([a0bffac](https://github.com/AZX-PBC-OSS/containerspec/commit/a0bffac84fa99a031df6990e030288e0d545cc58))
* **packages:** support PEP 508 / local wheel specs, index and install flags on uv_pip_install()/pip_install(), and pinned JS package managers ([#71](https://github.com/AZX-PBC-OSS/containerspec/issues/71)) ([7df16cd](https://github.com/AZX-PBC-OSS/containerspec/commit/7df16cd5bd28e62af0469df4d211ca9a9c77d04b)), closes [#63](https://github.com/AZX-PBC-OSS/containerspec/issues/63)
* **spec,renderers:** add BuildKit mounts on run_commands(), copy chmod=, label(expand=True), user(switch=False), and copy context options ([#70](https://github.com/AZX-PBC-OSS/containerspec/issues/70)) ([465532f](https://github.com/AZX-PBC-OSS/containerspec/commit/465532fe9fa927b62dc7c2a2ff9ef345eab0c84f)), closes [#62](https://github.com/AZX-PBC-OSS/containerspec/issues/62)


### Bug Fixes

* **backends:** raise docker buildx probe timeout from 5s to 30s ([#74](https://github.com/AZX-PBC-OSS/containerspec/issues/74)) ([c5ab12a](https://github.com/AZX-PBC-OSS/containerspec/commit/c5ab12af26895c96ecb696d967304829636fbdee))


### Code Refactoring

* **core:** decompose spec.py into focused internal modules and tighten static typing ([#68](https://github.com/AZX-PBC-OSS/containerspec/issues/68)) ([06c687f](https://github.com/AZX-PBC-OSS/containerspec/commit/06c687fd7aec262601f639979fa58b42ae3bd25c)), closes [#65](https://github.com/AZX-PBC-OSS/containerspec/issues/65)

## [0.5.1](https://github.com/AZX-PBC-OSS/containerspec/compare/v0.5.0...v0.5.1) (2026-12-11)


### Bug Fixes

* harden build lifecycle, package-manager rendering, and stage-graph cache identity ([#66](https://github.com/AZX-PBC-OSS/containerspec/issues/66)) ([ee8e871](https://github.com/AZX-PBC-OSS/containerspec/commit/ee8e871cd6a4e7b9d1893603704d6c07d3eb7df6))

## [0.5.0](https://github.com/AZX-PBC-OSS/containerspec/compare/v0.4.0...v0.5.0) (2026-12-10)


### Features

* **spec,context:** support hardened non-root user options, optional syntax directive, and .dockerignore negation ([#57](https://github.com/AZX-PBC-OSS/containerspec/issues/57)) ([9ac00e7](https://github.com/AZX-PBC-OSS/containerspec/commit/9ac00e7b0d8a7b011396da37340e25bd3a324a42))

## [0.4.0](https://github.com/AZX-PBC-OSS/containerspec/compare/v0.3.1...v0.4.0) (2026-12-10)


### Features

* enforce OCI digest payload checks and eager layer/spec validation ([#54](https://github.com/AZX-PBC-OSS/containerspec/issues/54)) ([be91a24](https://github.com/AZX-PBC-OSS/containerspec/commit/be91a249965833245054466efcde2aab008a91f2)), closes [#52](https://github.com/AZX-PBC-OSS/containerspec/issues/52) [#53](https://github.com/AZX-PBC-OSS/containerspec/issues/53)

## [0.3.1](https://github.com/AZX-PBC-OSS/containerspec/compare/v0.3.0...v0.3.1) (2026-12-09)


### Bug Fixes

* **deps:** bump nvm to 0.41.0, update GitHub Actions, and audit all extras ([09e8d89](https://github.com/AZX-PBC-OSS/containerspec/commit/09e8d892d087128200cfa8c56483cb527483c92c))

## [0.3.0](https://github.com/AZX-PBC-OSS/containerspec/compare/v0.2.0...v0.3.0) (2026-12-09)


### Features

* add configurable uv pins, tors redaction, host-independent copy hashing, and load_dockerignore ([#44](https://github.com/AZX-PBC-OSS/containerspec/issues/44)) ([7b3eb3a](https://github.com/AZX-PBC-OSS/containerspec/commit/7b3eb3a58383336f1ae95aaf326aa7dab1459a53)), closes [#37](https://github.com/AZX-PBC-OSS/containerspec/issues/37)
* add ImageSpec.label() and host-path-independent COPY staging ([#49](https://github.com/AZX-PBC-OSS/containerspec/issues/49)) ([a87a314](https://github.com/AZX-PBC-OSS/containerspec/commit/a87a3147f82bde6d9bb13d07e437d8b96a31e8b4))
* add ImageSpec.resolve_digests and resolved_digests support ([#48](https://github.com/AZX-PBC-OSS/containerspec/issues/48)) ([cc91717](https://github.com/AZX-PBC-OSS/containerspec/commit/cc9171726a5735893532840465e462801c0258fc)), closes [#43](https://github.com/AZX-PBC-OSS/containerspec/issues/43)


### Bug Fixes

* single-pass redaction, unified build-error path, and pin/workflow hardening ([#40](https://github.com/AZX-PBC-OSS/containerspec/issues/40)) ([d5cdb2d](https://github.com/AZX-PBC-OSS/containerspec/commit/d5cdb2d01a4a255056b924cf0a713ae7ac2555ff))


### Documentation

* fix non-executable quick-start examples and align API reference tables ([#47](https://github.com/AZX-PBC-OSS/containerspec/issues/47)) ([36921d7](https://github.com/AZX-PBC-OSS/containerspec/commit/36921d7319086c67445cfb41f9197ef388e43aaf)), closes [#42](https://github.com/AZX-PBC-OSS/containerspec/issues/42)

## [0.2.0](https://github.com/AZX-PBC-OSS/containerspec/compare/v0.1.7...v0.2.0) (2026-12-08)


### Features

* add portable buildkit=False rendering, Dockerfile expressiveness, and cache/lifecycle hardening ([#38](https://github.com/AZX-PBC-OSS/containerspec/issues/38)) ([1d216b0](https://github.com/AZX-PBC-OSS/containerspec/commit/1d216b09e95d8e16f84b666633b3c8ff41ef54f6))


### Bug Fixes

* derive staged build-context names from sha256, not salted hash() ([#29](https://github.com/AZX-PBC-OSS/containerspec/issues/29)) ([8a8e0cf](https://github.com/AZX-PBC-OSS/containerspec/commit/8a8e0cf3f775b717baa22824721dcdf015e3cb74))
* harden log redaction, target preflight, staging, and pin tooling ([#39](https://github.com/AZX-PBC-OSS/containerspec/issues/39)) ([bcf1f89](https://github.com/AZX-PBC-OSS/containerspec/commit/bcf1f89c8e1ff7f4d48a6614a18a6c42f9d6ab54))

## [0.1.7](https://github.com/AZX-PBC-OSS/containerspec/compare/v0.1.6...v0.1.7) (2026-07-22)


### Continuous Integration

* local self-contained publish workflow with attestations off ([#26](https://github.com/AZX-PBC-OSS/containerspec/issues/26)) ([861f9d6](https://github.com/AZX-PBC-OSS/containerspec/commit/861f9d6e44d189eec9bed26914a5b7f8826c93ed))

## [0.1.6](https://github.com/AZX-PBC-OSS/containerspec/compare/v0.1.5...v0.1.6) (2026-07-22)


### Bug Fixes

* reject shell-unsafe input in render sinks (user/chown/version/copy/env/FROM) ([#12](https://github.com/AZX-PBC-OSS/containerspec/issues/12)) ([9eba8de](https://github.com/AZX-PBC-OSS/containerspec/commit/9eba8de40baa9fd6fc60afe67429b9e0e8fd76e6))
* use valid buildah push argv for OCI export ([#14](https://github.com/AZX-PBC-OSS/containerspec/issues/14)) ([79be14e](https://github.com/AZX-PBC-OSS/containerspec/commit/79be14eed447e3d9cf1d22119d890d6ecf7fb119))

## [0.1.5](https://github.com/AZX-PBC-OSS/containerspec/compare/v0.1.4...v0.1.5) (2026-07-22)


### Bug Fixes

* rootless cache mounts + pnpm/yarn bootstrap ([f182168](https://github.com/AZX-PBC-OSS/containerspec/commit/f1821689c9a3f1549325d8d2dd2bc64be376dd71))
* UV_PYTHON_INSTALL_DIR=/opt/uv-python for rootless venv access ([f634537](https://github.com/AZX-PBC-OSS/containerspec/commit/f6345378dc3ab0ebe9f387eeac5dd9e737d984a3))

## [0.1.4](https://github.com/AZX-PBC-OSS/containerspec/compare/v0.1.3...v0.1.4) (2026-07-22)


### Bug Fixes

* idempotent user/group creation (groupadd/useradd || true) ([626fc30](https://github.com/AZX-PBC-OSS/containerspec/commit/626fc301e4c52c071a36433c4b18e8c0bcabae46))

## [0.1.3](https://github.com/AZX-PBC-OSS/containerspec/compare/v0.1.2...v0.1.3) (2026-07-22)


### Bug Fixes

* eliminate shell from package install renderers (exec-form RUN) ([b730984](https://github.com/AZX-PBC-OSS/containerspec/commit/b730984025c3dc75ae1284d1c3eb6e4e979abbda))

## [0.1.2](https://github.com/AZX-PBC-OSS/containerspec/compare/v0.1.1...v0.1.2) (2026-07-22)


### Bug Fixes

* pass the staged Dockerfile to backends explicitly ([#4](https://github.com/AZX-PBC-OSS/containerspec/issues/4)) ([9b06c6a](https://github.com/AZX-PBC-OSS/containerspec/commit/9b06c6a51c2a3ebe65e0fb76bd3e44aa22606681))

## [0.1.1](https://github.com/AZX-PBC-OSS/containerspec/compare/v0.1.0...v0.1.1) (2026-07-22)


### Bug Fixes

* build context staging for copy() — no more broken multi-stage builds ([a368a40](https://github.com/AZX-PBC-OSS/containerspec/commit/a368a4044961e77be5c53ef1608f7113030ad72f))
* build context staging for copy() — no more broken multi-stage builds ([bb1dfc4](https://github.com/AZX-PBC-OSS/containerspec/commit/bb1dfc46f98689e3a405356b952df220e85181ac))

## 0.1.0 (2026-07-22)


### Features

* containerspec v0.1.0 — fluent, content-hashed image builder ([a905a65](https://github.com/AZX-PBC-OSS/containerspec/commit/a905a6573ad43783b45e891b2c9d8137f416787f))


### Bug Fixes

* remove .serena from repo, add to .gitignore ([b57e3fc](https://github.com/AZX-PBC-OSS/containerspec/commit/b57e3fc4345e952f31237441d1328793e09128c7))

## Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
