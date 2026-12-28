#!/command/with-contenv bashio

language=$(bashio::config 'language')
device=$(bashio::config 'device')
model=$(bashio::config 'model')
args=(
  --uri tcp://0.0.0.0:10300
  --language "${language}"
  --device "${device}"
  --model "${model}"
)

if ! bashio::config.true 'clean_transcript'; then
  args+=(--no-clean-transcript)
fi

bashio::log.info "Starting Wyoming Cohere Transcribe (model=${model}, language=${language}, device=${device})"
exec wyoming-cohere-transcribe "${args[@]}"
