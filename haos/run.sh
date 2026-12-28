#!/command/with-contenv bashio

language=$(bashio::config 'language')
device=$(bashio::config 'device')
model=$(bashio::config 'model')
web_ui=$(bashio::config 'web_ui')
web_ui_port=$(bashio::config 'web_ui_port')
history_limit=$(bashio::config 'history_limit')
args=(
  --uri tcp://0.0.0.0:10300
  --language "${language}"
  --device "${device}"
  --model "${model}"
)

if ! bashio::config.true 'clean_transcript'; then
  args+=(--no-clean-transcript)
fi

if bashio::config.true 'web_ui'; then
  args+=(--web-ui)
else
  args+=(--no-web-ui)
fi
args+=(
  --web-ui-port "${web_ui_port}"
  --history-limit "${history_limit}"
  --audio-dir /data/audio
)

bashio::log.info "Starting Wyoming Cohere Transcribe (model=${model}, language=${language}, device=${device}, web_ui=${web_ui}, web_ui_port=${web_ui_port})"
exec wyoming-cohere-transcribe "${args[@]}"
