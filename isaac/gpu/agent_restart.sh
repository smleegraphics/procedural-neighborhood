#!/bin/bash
# isaac.restart_cmd's target (agent/topologies/mac_remote_isaac.toml): restart Isaac with SCENE opened at startup.
# Returns at once; the agent then waits for the extension to answer and the scene to finish opening.
exec bash "$(dirname "$0")/agent_up.sh" "$1" "${AGENT_MODE:-stream}"
