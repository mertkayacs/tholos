# Changelog

## [0.3.1](https://github.com/mertkayacs/tholos/compare/v0.3.0...v0.3.1) (2026-12-19)


### Documentation

* **contributing:** welcome big pull requests ([d5f4de0](https://github.com/mertkayacs/tholos/commit/d5f4de0e703e8f2740597839344970c4cc95863f))

## [0.3.0](https://github.com/mertkayacs/tholos/compare/v0.2.0...v0.3.0) (2026-12-19)


### Features

* **cli:** export a table from the command line ([#52](https://github.com/mertkayacs/tholos/issues/52)) ([7e1a76d](https://github.com/mertkayacs/tholos/commit/7e1a76d1643cbcb655a71244dfb50569b2af98af))


### Bug Fixes

* **search:** support punctuation in plain terms ([#40](https://github.com/mertkayacs/tholos/issues/40)) ([fd7d447](https://github.com/mertkayacs/tholos/commit/fd7d44758cd2ec51c0fdb7100a9281478961e971))


### Documentation

* **readme:** add a live downloads badge from the reach-totals feed ([#49](https://github.com/mertkayacs/tholos/issues/49)) ([6a42450](https://github.com/mertkayacs/tholos/commit/6a42450666f56856427c153a4e64cae2227c68e2))
* **readme:** add sponsorship section ([e1f3833](https://github.com/mertkayacs/tholos/commit/e1f3833ed1a5d30798cdd45273e5ef3b15ddf9e7))
* **readme:** break downloads down by platform ([#51](https://github.com/mertkayacs/tholos/issues/51)) ([c53fe5a](https://github.com/mertkayacs/tholos/commit/c53fe5a35b88cc8112fafa70adc88120307f15fc))
* **readme:** shorten sponsorship note ([4799a8a](https://github.com/mertkayacs/tholos/commit/4799a8a2cc87d76a3fef4a186917c7ede381a812))

## [0.2.0](https://github.com/mertkayacs/tholos/compare/v0.1.3...v0.2.0) (2026-12-14)


### Features

* **web:** add json download to run pages ([#45](https://github.com/mertkayacs/tholos/issues/45)) ([459ac6d](https://github.com/mertkayacs/tholos/commit/459ac6d92c4f84cdbe85c8ce5d0a303a9478f1a6)), closes [#44](https://github.com/mertkayacs/tholos/issues/44)


### Bug Fixes

* **cli:** reject out-of-range --port before starting the server ([#25](https://github.com/mertkayacs/tholos/issues/25)) ([f518638](https://github.com/mertkayacs/tholos/commit/f51863832b3f0f14687694d39b0a523d155f74ef))
* **deps:** bump certifi to 2026.10.23 ([c01f51b](https://github.com/mertkayacs/tholos/commit/c01f51b0766ccd30231ccd6b52be39ec82f30af5))
* **export:** allow non-ASCII table names in CSV/XLSX downloads ([#41](https://github.com/mertkayacs/tholos/issues/41)) ([bc1123f](https://github.com/mertkayacs/tholos/commit/bc1123fed653054bdb77985241f8f09e346a9905))
* **models:** validate temperature before saving ([#33](https://github.com/mertkayacs/tholos/issues/33)) ([206d7d0](https://github.com/mertkayacs/tholos/commit/206d7d08a42a6243ab7b65b06333b11c2775eef6))
* preserve schedule enabled state after validation errors ([96ad651](https://github.com/mertkayacs/tholos/commit/96ad651fc20d76adf00089298e43f68937cb2f5d))
* reject schedule intervals over 366 days ([#34](https://github.com/mertkayacs/tholos/issues/34)) ([3458219](https://github.com/mertkayacs/tholos/commit/34582195828f196b8b9b0a128056c2eeb0779c9f))
* use row index in table cell aria-labels ([#17](https://github.com/mertkayacs/tholos/issues/17)) ([f3796aa](https://github.com/mertkayacs/tholos/commit/f3796aa0e6129e88064ce99a6eaa7928133aa69e)), closes [#14](https://github.com/mertkayacs/tholos/issues/14)
* **workspace:** reject blank schedule prompts ([#35](https://github.com/mertkayacs/tholos/issues/35)) ([a09081c](https://github.com/mertkayacs/tholos/commit/a09081cbeb484354ce456d9d47043215ed0d024d)), closes [#32](https://github.com/mertkayacs/tholos/issues/32)
* **workspace:** reject blank task titles ([#39](https://github.com/mertkayacs/tholos/issues/39)) ([7aaf234](https://github.com/mertkayacs/tholos/commit/7aaf234fe73008fc7432a26d7e9987e831e32ac3))


### Reverts

* **deps:** restore the lockfile and base image before the checks ran ([e2a5198](https://github.com/mertkayacs/tholos/commit/e2a5198c4386999db751a3b2cf45d93d458e48b0))


### Documentation

* add contributor guide and issue forms ([92597a0](https://github.com/mertkayacs/tholos/commit/92597a06aea765db2e6869026a4b796c8ee93287))
* **contributing:** explain how to claim an issue ([#42](https://github.com/mertkayacs/tholos/issues/42)) ([11be51e](https://github.com/mertkayacs/tholos/commit/11be51ecac7480827e6ecea7b7f7cf90566dd67f))
* **readme:** add CI badge, good first issue pointer and cross-links ([88fa139](https://github.com/mertkayacs/tholos/commit/88fa1398926007455914bb9644b06a118bd3e457))
* **readme:** show contributor avatars under the intro ([39c546b](https://github.com/mertkayacs/tholos/commit/39c546b538977e4a3b9f003f350499ca7fdd7777))
* **readme:** use sharp media ([5698512](https://github.com/mertkayacs/tholos/commit/56985128efec3d2b0f38d3f1f516b351d291bd78))
