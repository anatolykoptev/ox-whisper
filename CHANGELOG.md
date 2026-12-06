# Changelog

## [0.9.3](https://github.com/anatolykoptev/ox-whisper/compare/v0.9.2...v0.9.3) (2026-12-06)


### Fixed

* **release:** build artifacts on release published; krolik timer is the only creator ([#80](https://github.com/anatolykoptev/ox-whisper/issues/80)) ([a79c8d1](https://github.com/anatolykoptev/ox-whisper/commit/a79c8d149f6ddf9953cb2c3f734ef84365eed5b8))


### Documentation

* bring repository documents up to the repo-standards set ([#73](https://github.com/anatolykoptev/ox-whisper/issues/73)) ([d0c5dac](https://github.com/anatolykoptev/ox-whisper/commit/d0c5dac08712960a7cc9fb854677765f3ba14a24))
* **vendor:** add upstream MIT LICENSE to vendored sherpa-rs crates ([#77](https://github.com/anatolykoptev/ox-whisper/issues/77)) ([bed1750](https://github.com/anatolykoptev/ox-whisper/commit/bed17508fbbc0b59d42a0bb5fca823e9c2477bdb))

## [0.9.2](https://github.com/anatolykoptev/ox-whisper/compare/v0.9.1...v0.9.2) (2026-10-03)


### Fixed

* end the /health 503 latch, bound shutdown, harden the encoder check ([#69](https://github.com/anatolykoptev/ox-whisper/issues/69)) ([7174107](https://github.com/anatolykoptev/ox-whisper/commit/7174107016a60a4982fc37261701eff44593f2b1))

## [0.9.1](https://github.com/anatolykoptev/ox-whisper/compare/v0.9.0...v0.9.1) (2026-10-02)


### Added

* **transcribe:** decode contiguous audio cut at quiet points, not the VAD path ([#67](https://github.com/anatolykoptev/ox-whisper/issues/67)) ([1d3bdaf](https://github.com/anatolykoptev/ox-whisper/commit/1d3bdaf90efca63a8a4dbfc87ac9491b880ea35f))

## [0.9.0](https://github.com/anatolykoptev/ox-whisper/compare/v0.8.3...v0.9.0) (2026-10-02)


### ⚠ BREAKING CHANGES

* POST /transcribe, /transcribe/upload and /transcribe/stream are removed (404). An unknown response_format is HTTP 400 instead of json. /v1/listen answers 400 to a sample_rate other than 16000.
* Moonshine, the Zipformer/GigaAM `ru` path and the English punctuation model are removed, so the `MOONSHINE_MODELS_DIR`, `ZIPFORMER_RU_DIR`, `PUNCT_MODEL`/`PUNCT_VOCAB` and `PARAKEET_LANGS` settings (and `PARAKEET_LANGS=off` as a rollback) no longer exist; roll back by running the previous image tag. Requests with a language Parakeet does not cover now get HTTP 400 instead of English text. `diarize=true` gets HTTP 400; the `utterances` and `language_confidence` fields of verbose_json, the `punctuate` option and the WebSocket `punctuate`/`smart_format` parameters are removed. verbose_json has no `language` when the request sent none. /health no longer has a `punctuation` field and answers 503 while Parakeet cannot serve. The service exits at startup when Parakeet cannot be loaded. The PARAKEET_POOL_SIZE default is 1 (it was POOL_SIZE, default 2).

### Added

* drop the native endpoints, refuse unknown response formats and non-16k streams ([53d9d00](https://github.com/anatolykoptev/ox-whisper/commit/53d9d00064985293af5154a008edb8767d8c16a5))
* serve every request with Parakeet and refuse languages it cannot decode ([c1921fe](https://github.com/anatolykoptev/ox-whisper/commit/c1921fe8d46697284e3ec91c61f78d9914fdc521))


### Fixed

* skip smart_format without a language, pick one model precision, upgrade notes ([39faf9e](https://github.com/anatolykoptev/ox-whisper/commit/39faf9e477de0bd1a61f172e8f792bb16a909735))
* **stt:** close the WS cleanly, skip failed interim decodes, keep the ffmpeg probe ([171bdae](https://github.com/anatolykoptev/ox-whisper/commit/171bdaefd9cf6086d21912953a96c71e70c9b151))
* **stt:** stop leaking upload temp files, bound the WS buffer, keep Parakeet resident ([341a139](https://github.com/anatolykoptev/ox-whisper/commit/341a13996cc47f5752927a07a858f2d699948193))

## [0.8.3](https://github.com/anatolykoptev/ox-whisper/compare/v0.8.2...v0.8.3) (2026-10-02)


### Fixed

* **ci:** publish versioned image tags on release ([#60](https://github.com/anatolykoptev/ox-whisper/issues/60)) ([73ae020](https://github.com/anatolykoptev/ox-whisper/commit/73ae0206db65074d7248a9d3dee605ce2dee8683))


### Documentation

* document Parakeet as the default and fetch it at install ([#57](https://github.com/anatolykoptev/ox-whisper/issues/57)) ([e49518e](https://github.com/anatolykoptev/ox-whisper/commit/e49518ec1d75cd5b089e4e4c8582f38934c33a28))

## [0.8.2](https://github.com/anatolykoptev/ox-whisper/compare/v0.8.1...v0.8.2) (2026-10-02)


### Added

* **stt:** route ru, en and European languages to Parakeet TDT v3 (stacked on [#54](https://github.com/anatolykoptev/ox-whisper/issues/54)) ([#52](https://github.com/anatolykoptev/ox-whisper/issues/52)) ([8d66620](https://github.com/anatolykoptev/ox-whisper/commit/8d66620d0d2855fd122bb2721c85440a8c0ff8e1))
* **tts:** supervise the tts-server child process ([#47](https://github.com/anatolykoptev/ox-whisper/issues/47)) ([c5109fc](https://github.com/anatolykoptev/ox-whisper/commit/c5109fc947725d5dbe39e7303ed958b2ea45977f))


### Fixed

* **stt:** harden the shared VAD and recognizer pools ([d15312a](https://github.com/anatolykoptev/ox-whisper/commit/d15312a31522de70b7a8494a4eb27995218a5e6b))
* **vad,pool:** stop empty transcripts; bound batch memory and pool waits ([25179d7](https://github.com/anatolykoptev/ox-whisper/commit/25179d7713943516ecdaf2b83b1796940b3b42ea))
* **vad:** reset the shared detector before each request ([60f2298](https://github.com/anatolykoptev/ox-whisper/commit/60f229835a2d6fcad9a4d48f1d7e75366d8d7f01))
* **vad:** use sherpa-onnx's 20 s max_speech_duration ([2b32b67](https://github.com/anatolykoptev/ox-whisper/commit/2b32b6797abe531fe82f9608368ae871a88ee40e))

## [0.8.1](https://github.com/anatolykoptev/ox-whisper/compare/v0.8.0...v0.8.1) (2026-07-13)


### Fixed

* address panic/correctness bugs from issue [#29](https://github.com/anatolykoptev/ox-whisper/issues/29) ([6d8c695](https://github.com/anatolykoptev/ox-whisper/commit/6d8c6951653e240289ed7b71e84e205c1693d7c4))
* **pool:** prevent race on evicted-slot reinit ([5403353](https://github.com/anatolykoptev/ox-whisper/commit/5403353e7f77d3b88c870ad61840b646cbb83c78))

## [0.8.0](https://github.com/anatolykoptev/ox-whisper/compare/v0.7.0...v0.8.0) (2026-05-11)


### Features

* **docker:** add sccache + mold для signal-grade build cache ([#26](https://github.com/anatolykoptev/ox-whisper/issues/26)) ([54682c2](https://github.com/anatolykoptev/ox-whisper/commit/54682c27b37bda5eae79123f84d77c136c9b16f2))
* **security:** add cargo-deny config + adopt nextest ([#24](https://github.com/anatolykoptev/ox-whisper/issues/24)) ([6876b0a](https://github.com/anatolykoptev/ox-whisper/commit/6876b0a4db1d4efe4ea10d39cd8f244a35f19c3f))


### Bug Fixes

* **docker:** remove RUSTC_WRAPPER=sccache to fix E0463 tracing_attributes ([#27](https://github.com/anatolykoptev/ox-whisper/issues/27)) ([5b9da89](https://github.com/anatolykoptev/ox-whisper/commit/5b9da8928994f8c70e84b00e84ebf3bd30f8f785))

## [0.7.0](https://github.com/anatolykoptev/ox-whisper/compare/v0.6.1...v0.7.0) (2026-05-09)


### Features

* **pool:** opt-in idle model eviction ([#19](https://github.com/anatolykoptev/ox-whisper/issues/19)) ([86e18fe](https://github.com/anatolykoptev/ox-whisper/commit/86e18fec36df7b2b34ee5529a75d0c8b3031bd39))

## [0.6.1](https://github.com/anatolykoptev/ox-whisper/compare/v0.6.0...v0.6.1) (2026-04-28)


### Bug Fixes

* **dockerfile:** bust cargo-chef stub binary before final link ([#10](https://github.com/anatolykoptev/ox-whisper/issues/10)) ([5ba9508](https://github.com/anatolykoptev/ox-whisper/commit/5ba95086b36c1dfa6a32ff95633dd4a8d7374b13))

## [0.6.0](https://github.com/anatolykoptev/ox-whisper/compare/ox-whisper-v0.5.0...ox-whisper-v0.6.0) (2026-04-28)


### Features

* add audio processing (WAV parse, PCM→f32, ffmpeg) ([ef3c21c](https://github.com/anatolykoptev/ox-whisper/commit/ef3c21ccc150062e990dbdb23bb88fb01a830607))
* add auto-paragraphs by pause detection ([314f56f](https://github.com/anatolykoptev/ox-whisper/commit/314f56fff488753fa2161eeaf43a038fef5f7682))
* add custom_spelling post-processing for domain terminology ([4982e59](https://github.com/anatolykoptev/ox-whisper/commit/4982e59959b29233aa9fd7431203c6c404a42f40))
* add Dockerfile with multi-stage build ([165a334](https://github.com/anatolykoptev/ox-whisper/commit/165a334aef62aa0d451c1686ff8bbc85b3e9ef00))
* add extra passthrough for request metadata ([263432d](https://github.com/anatolykoptev/ox-whisper/commit/263432dc6e2d54b49078f4be9789d3f9125a88c6))
* add GigaAM v2 CTC (NeMo) as primary RU model ([a623036](https://github.com/anatolykoptev/ox-whisper/commit/a623036f96bfe75ddc272713c41388bbe9bb94b2))
* add keyword boosting via fuzzy Levenshtein matching ([1697eea](https://github.com/anatolykoptev/ox-whisper/commit/1697eea8f49ab165dd1baccc70244adda37b065e))
* add language_confidence to detection and verbose_json ([b487d69](https://github.com/anatolykoptev/ox-whisper/commit/b487d69ed52b57b6de84d31c1467b1653f01e34f))
* add model loading, VAD wrapper, and punctuation ([9540e00](https://github.com/anatolykoptev/ox-whisper/commit/9540e005c4b01d59564ff23e3cdb712e6b7c883e))
* add OpenAI-compatible /v1/audio/transcriptions API (v0.2.0) ([8430310](https://github.com/anatolykoptev/ox-whisper/commit/84303105cc6c676ccd7d82967e70dd53e2f0dfa6))
* add PII redaction (regex Phase 1) — phone, email, SSN, CC, IP ([c30c80b](https://github.com/anatolykoptev/ox-whisper/commit/c30c80b01ae9d8851576123f772902cf74bd7b83))
* add recognizer pool for concurrent transcription (POOL_SIZE env var) ([68b38ba](https://github.com/anatolykoptev/ox-whisper/commit/68b38ba4ae64f0109ed391fd8d18221052e9eac3))
* add smart formatting / ITN — numbers, currency, percent (EN+RU) ([56e06c2](https://github.com/anatolykoptev/ox-whisper/commit/56e06c2f886f392ba42e2e3ebb11aa8d1959faab))
* add speaker diarization via sherpa-onnx pyannote+ERes2Net ([45f0ffb](https://github.com/anatolykoptev/ox-whisper/commit/45f0ffb0f3b67b349377e7fcd25d38726ea46718))
* add SSE streaming endpoint /transcribe/stream ([588f1b3](https://github.com/anatolykoptev/ox-whisper/commit/588f1b3e9328af45594959b2b760e4c8aa039dea))
* add text chunking with split priority ([4e04a47](https://github.com/anatolykoptev/ox-whisper/commit/4e04a470ce98bc199c21b85a7c2731b5187d3ac8))
* add transcription pipeline and HTTP handlers ([2414e10](https://github.com/anatolykoptev/ox-whisper/commit/2414e106f6fd0ddea58145a5bc208c955ea889db))
* add WebSocket streaming endpoint at /v1/listen ([3dd2f5e](https://github.com/anatolykoptev/ox-whisper/commit/3dd2f5eaae2684ae34520e5160a5be104e76f37b))
* add word timestamps, configurable VAD, and hallucination retry ([059d600](https://github.com/anatolykoptev/ox-whisper/commit/059d60047cc100fde09f5f13f7f840155941019d))
* auto-detect NeMo transducer models, add experiments doc ([a0f33ce](https://github.com/anatolykoptev/ox-whisper/commit/a0f33ce9668a973923120783abed9914087680aa))
* install.sh + docker-compose.yml + scripts/download-models.sh ([#6](https://github.com/anatolykoptev/ox-whisper/issues/6)) ([71ccd32](https://github.com/anatolykoptev/ox-whisper/commit/71ccd32bf3dd448828baa707c7efe009cd50aab8))
* Prometheus metrics on :9092 ([#4](https://github.com/anatolykoptev/ox-whisper/issues/4)) ([425785f](https://github.com/anatolykoptev/ox-whisper/commit/425785f5cf9a1fe0c6935f869fbaecc9b4100775))
* scaffold ox-whisper project with config and stub server ([aaa2722](https://github.com/anatolykoptev/ox-whisper/commit/aaa2722fbdfd8c5c579e273cfaa194b1a1de848c))
* update sherpa-onnx to v1.12.28, add confidence scores and GigaAM v3 architecture ([81577bf](https://github.com/anatolykoptev/ox-whisper/commit/81577bf6ce25fe1c974313ce400c57e6995d1207))
* upgrade to Moonshine v2 + CnnBilstm punctuation + sherpa-onnx v1.12.28 ([5fc200e](https://github.com/anatolykoptev/ox-whisper/commit/5fc200ecfa9895a1d1bc9d26555714260fecb371))
* WebSocket review fixes, test script, bump to v0.5.0 ([5881b38](https://github.com/anatolykoptev/ox-whisper/commit/5881b3849c6c510e3d4f1964689fcf548610649d))


### Bug Fixes

* add 50ms silence padding to VAD segments to reduce boundary artifacts ([277e4f6](https://github.com/anatolykoptev/ox-whisper/commit/277e4f6ed4a1f3ce11cfbde82501dd8a24a9992a))
* bug fixes + spawn_blocking optimization ([29283a1](https://github.com/anatolykoptev/ox-whisper/commit/29283a166d0832d8b064db3729f5340ecc433138))
* correct model detection, chunk size, punctuation and remove audio limit ([19b09fb](https://github.com/anatolykoptev/ox-whisper/commit/19b09fb3f57373845f759f8fde4c35feeecb9322))
* PII redaction — tighten phone regex, fix word counter, add mixed test ([07b9fab](https://github.com/anatolykoptev/ox-whisper/commit/07b9fab5864229bfaef8976e680bbffa16ae63dd))
* skip duplicate punctuation for EN, retry empty Moonshine chunks ([9d75a30](https://github.com/anatolykoptev/ox-whisper/commit/9d75a303fad674da97678f7935dda836cf054150))
* use Moonshine v1 model format compatible with sherpa-rs 0.6.8 ([f258ea0](https://github.com/anatolykoptev/ox-whisper/commit/f258ea0b04d6e48ebf5a1a767f4826b4e66a7dce))
* word timestamps, PII regex, spelling punctuation; bump to v0.4.0 ([d1e95d7](https://github.com/anatolykoptev/ox-whisper/commit/d1e95d74789109b73bf0c11b0fc7a2cae60dbdd2))


### Performance Improvements

* enable ORT_ENABLE_ALL graph optimization, batch decode, XNNPACK provider ([5822dbd](https://github.com/anatolykoptev/ox-whisper/commit/5822dbd0f6da58d700097ee1817a7ccc94fdf57c))
* set sample_rate, feature_dim and decoding_method for TransducerConfig ([61b00ff](https://github.com/anatolykoptev/ox-whisper/commit/61b00ff38c4e04ce8d1acdda985927d3cde324f0))
