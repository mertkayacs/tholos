# Changelog

## [0.6.0](https://github.com/mertkayacs/tholos/compare/v0.5.0...v0.6.0) (2026-12-31)


### Features

* **activity:** filter events by actor and kind ([#137](https://github.com/mertkayacs/tholos/issues/137)) ([cdcc292](https://github.com/mertkayacs/tholos/commit/cdcc2923fb14f875eb24289a09408bce62ebef90)), closes [#43](https://github.com/mertkayacs/tholos/issues/43)


### Bug Fixes

* **telegram:** persist question reply mappings across restarts ([#135](https://github.com/mertkayacs/tholos/issues/135)) ([da4462b](https://github.com/mertkayacs/tholos/commit/da4462bc92736f9466100097f75e670e61629fb1)), closes [#133](https://github.com/mertkayacs/tholos/issues/133)


### Documentation

* **readme:** document the serve host, port and home options ([#138](https://github.com/mertkayacs/tholos/issues/138)) ([ff6d73d](https://github.com/mertkayacs/tholos/commit/ff6d73df7be551246c665dea5e064efd08df338f))

## [0.5.0](https://github.com/mertkayacs/tholos/compare/v0.4.1...v0.5.0) (2026-12-27)


### Features

* **notes:** restore a previous note version as a new version ([#120](https://github.com/mertkayacs/tholos/issues/120)) ([2283e0b](https://github.com/mertkayacs/tholos/commit/2283e0b879dfbd4de15a30c2caaad9c08974cf75))
* **web:** add table filtering and sorting controls ([#129](https://github.com/mertkayacs/tholos/issues/129)) ([d8c1b5b](https://github.com/mertkayacs/tholos/commit/d8c1b5b8cc47c0a5b86653037746fabcf07e89fe))
* **web:** show owner tasks on the board and let the owner mark them done ([#130](https://github.com/mertkayacs/tholos/issues/130)) ([5d7f1dd](https://github.com/mertkayacs/tholos/commit/5d7f1dd92d9ed7be63c3169ecfd65b81924b8ab3))


### Bug Fixes

* **web:** preserve board drafts across live refreshes ([#132](https://github.com/mertkayacs/tholos/issues/132)) ([b374d17](https://github.com/mertkayacs/tholos/commit/b374d1749157e6b7f0d86782168f9c4e823c0820))

## [0.4.1](https://github.com/mertkayacs/tholos/compare/v0.4.0...v0.4.1) (2026-12-27)


### Bug Fixes

* **web:** also show agent form errors beside submit button ([#123](https://github.com/mertkayacs/tholos/issues/123)) ([ef7b322](https://github.com/mertkayacs/tholos/commit/ef7b322450c2526d1d98e270991fe8ebae0d1518))
* **web:** keep balanced parentheses in Markdown link targets ([#114](https://github.com/mertkayacs/tholos/issues/114)) ([447033c](https://github.com/mertkayacs/tholos/commit/447033c78c5c6178f6370d9bba2b40e2d6e516f2))
* **web:** keep new-task fields after server validation errors ([#116](https://github.com/mertkayacs/tholos/issues/116)) ([3c2c020](https://github.com/mertkayacs/tholos/commit/3c2c020982d15da7419a228fe0308ea29919fabe))
* **web:** reject stale model edits after deletion ([#115](https://github.com/mertkayacs/tholos/issues/115)) ([3e8afcf](https://github.com/mertkayacs/tholos/commit/3e8afcf0a7191ee59feb376d12479ec6c48ee62e))
* **web:** say 'An agent' in duplicate agent error ([#127](https://github.com/mertkayacs/tholos/issues/127)) ([84321f6](https://github.com/mertkayacs/tholos/commit/84321f6bd484973f94be5185b01d921a39fb4c2d))
* **web:** start fresh SSE streams at latest event ([#118](https://github.com/mertkayacs/tholos/issues/118)) ([3ceec56](https://github.com/mertkayacs/tholos/commit/3ceec564351d542264a3a375445850391fb2611a))


### Documentation

* **readme:** drop fixed test count and bump BibTeX version to 0.4.0 ([#122](https://github.com/mertkayacs/tholos/issues/122)) ([5589b17](https://github.com/mertkayacs/tholos/commit/5589b1788e55ead1a910a364fc5f3866983bc4de))
* **release:** keep README citation version in sync ([#126](https://github.com/mertkayacs/tholos/issues/126)) ([ffc97e1](https://github.com/mertkayacs/tholos/commit/ffc97e13d1659beb9f20a0f91769a24aaada1d76))

## [0.4.0](https://github.com/mertkayacs/tholos/compare/v0.3.0...v0.4.0) (2026-12-26)


### Features

* **web:** add workspace search page ([#65](https://github.com/mertkayacs/tholos/issues/65)) ([0944af5](https://github.com/mertkayacs/tholos/commit/0944af56a8ea21eaddc8286560c5dd8d3b94d34b))
* **web:** refresh active run pages via SSE ([#93](https://github.com/mertkayacs/tholos/issues/93)) ([4cd2e96](https://github.com/mertkayacs/tholos/commit/4cd2e96b545bf8bb3c767de4762702e338d25192))
* **web:** support CSV imports into existing tables ([#64](https://github.com/mertkayacs/tholos/issues/64)) ([d7adc87](https://github.com/mertkayacs/tholos/commit/d7adc8733ec776f089dbed06ac8a54e8a65a4f59))


### Bug Fixes

* **agents:** preserve form edits when a selected model disappears ([#107](https://github.com/mertkayacs/tholos/issues/107)) ([32a23c6](https://github.com/mertkayacs/tholos/commit/32a23c6a40202b8d02d4c0156de8d1077d52b262))
* **board:** keep stopped runs in the done lane ([#77](https://github.com/mertkayacs/tholos/issues/77)) ([2db69af](https://github.com/mertkayacs/tholos/commit/2db69af21b8a875b233da59db6a53404c0514976))
* **cli:** create missing parent folders for --out ([#63](https://github.com/mertkayacs/tholos/issues/63)) ([d95d803](https://github.com/mertkayacs/tholos/commit/d95d803c12ce8c1835eea50a5e27ab97cb9a88e3))
* **notes:** show saved bodies in recent versions ([#76](https://github.com/mertkayacs/tholos/issues/76)) ([66ec6d9](https://github.com/mertkayacs/tholos/commit/66ec6d922dd4d250ab39817c4bf3dd9c61e80f33))
* Preserve model and tool choices after agent creation errors [#70](https://github.com/mertkayacs/tholos/issues/70) ([#97](https://github.com/mertkayacs/tholos/issues/97)) ([c074d42](https://github.com/mertkayacs/tholos/commit/c074d42879f050a362d308d3c853fc62cb0fce53))
* **settings:** validate model test response before reporting success ([#104](https://github.com/mertkayacs/tholos/issues/104)) ([d9f5a34](https://github.com/mertkayacs/tholos/commit/d9f5a3406efeaff90e3ad0dcfff8835c011050f8))
* **tables:** reject stale row deletions ([#85](https://github.com/mertkayacs/tholos/issues/85)) ([fcf5613](https://github.com/mertkayacs/tholos/commit/fcf5613f620b1c01cdbb8f66aa9dfea1f782f6bb))
* **web:** align and style CSV upload controls ([#66](https://github.com/mertkayacs/tholos/issues/66)) ([03d5ec8](https://github.com/mertkayacs/tholos/commit/03d5ec8a80bac9591db8b4d3098431e4dd59ecfe))
* **web:** name the memory in each delete button ([#86](https://github.com/mertkayacs/tholos/issues/86)) ([6a3d55e](https://github.com/mertkayacs/tholos/commit/6a3d55e69a55fa5a43a006f35c89995f16aa3c89))
* **web:** preserve literal markdown in inline code spans ([#74](https://github.com/mertkayacs/tholos/issues/74)) ([928dc35](https://github.com/mertkayacs/tholos/commit/928dc350f19f67e26d1bd37281a6697fc4671a97))
* **web:** preserve model values after validation errors ([#102](https://github.com/mertkayacs/tholos/issues/102)) ([f1bf0a0](https://github.com/mertkayacs/tholos/commit/f1bf0a006f7ca33ab4113fbd0381f550e101ee81))
* **web:** preserve schedule values after validation errors ([#105](https://github.com/mertkayacs/tholos/issues/105)) ([a2dc907](https://github.com/mertkayacs/tholos/commit/a2dc9074da80b1cdbc05d3db9a7ba13e29bfbb4a))
* **web:** refresh recent changes after table edits ([#108](https://github.com/mertkayacs/tholos/issues/108)) ([02b13ae](https://github.com/mertkayacs/tholos/commit/02b13aef9db8ccba9f5345b2608cc14489a4fbca))
* **web:** refresh the note preview after saving ([#73](https://github.com/mertkayacs/tholos/issues/73)) ([72ce25b](https://github.com/mertkayacs/tholos/commit/72ce25b91e5305c169426010c8115bda11c17645))
* **web:** use the saved timeout when testing a model ([#103](https://github.com/mertkayacs/tholos/issues/103)) ([3abd2bb](https://github.com/mertkayacs/tholos/commit/3abd2bb67e2d3555b2a3360c979fc4e3c31fa3e1))
* **workspace:** prevent stopping completed runs ([#92](https://github.com/mertkayacs/tholos/issues/92)) ([2136ad3](https://github.com/mertkayacs/tholos/commit/2136ad3dbad5911ee5825c28a3f43652de56a0c8))


### Documentation

* **contributing:** welcome big pull requests ([d5f4de0](https://github.com/mertkayacs/tholos/commit/d5f4de0e703e8f2740597839344970c4cc95863f))
* **readme:** explain how Telegram assigns tasks to agents ([#98](https://github.com/mertkayacs/tholos/issues/98)) ([4cf8d2a](https://github.com/mertkayacs/tholos/commit/4cf8d2af9bf922924f3f4dca69e52a3562196677))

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
