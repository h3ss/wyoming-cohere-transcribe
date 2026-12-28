#!/command/with-contenv bashio

language=$(bashio::config 'language')
device=$(bashio::config 'device')
model=$(bashio::config 'model')
history_limit=$(bashio::config 'history_limit')
ingress_port=$(bashio::app.ingress_port)
args=(
  --uri tcp://0.0.0.0:10300
  --auto-port
  --language "${language}"
  --device "${device}"
  --model "${model}"
  --web-ui
  --web-ui-port "${ingress_port}"
  --ha-auth
  --db-path /data/history.db
  --history-limit "${history_limit}"
  --audio-dir /data/audio
)

if ! bashio::config.true 'clean_transcript'; then
  args+=(--no-clean-transcript)
fi

bashio::log.info "Starting Wyoming Cohere Transcribe (model=${model}, language=${language}, device=${device}, ha_auth=true, web_ui_port=${ingress_port})"
exec wyoming-cohere-transcribe "${args[@]}"
