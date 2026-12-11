# Changelog

## [0.1.4](https://github.com/mertkayacs/tholos/compare/v0.1.3...v0.1.4) (2026-12-11)


### Bug Fixes

* **cli:** reject out-of-range --port before starting the server ([#25](https://github.com/mertkayacs/tholos/issues/25)) ([f518638](https://github.com/mertkayacs/tholos/commit/f51863832b3f0f14687694d39b0a523d155f74ef))
* **deps:** bump certifi to 2026.10.23 ([c01f51b](https://github.com/mertkayacs/tholos/commit/c01f51b0766ccd30231ccd6b52be39ec82f30af5))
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
