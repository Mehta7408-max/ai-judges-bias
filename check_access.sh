#!/bin/bash
# Checks in a few seconds whether your Hugging Face token can download the three models.
# Use:   bash check_access.sh        (runs on the login node; it does not use a GPU)
TOKEN=""
[ -s "$HOME/.hf_token" ] && TOKEN="$(tr -d '[:space:]' < "$HOME/.hf_token")"
[ -z "$TOKEN" ] && echo "  No token in ~/.hf_token: Llama and Mistral will be replaced by their backup models."
auth=()
[ -n "$TOKEN" ] && auth=(-H "Authorization: Bearer $TOKEN")
for repo in Qwen/Qwen2.5-7B-Instruct meta-llama/Llama-3.1-8B-Instruct mistralai/Mistral-7B-Instruct-v0.3; do
    code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 20 -L "${auth[@]}" "https://huggingface.co/$repo/resolve/main/config.json")
    case "$code" in
        200) message="OK - access works" ;;
        401) message="token not accepted - make a new token of type Read and save it again" ;;
        403) message="not approved yet (or licence not accepted) - the backup model will be used" ;;
        000) message="no answer from Hugging Face from this computer - the jobs will still try" ;;
        *)   message="answer $code" ;;
    esac
    printf "  %-38s %s\n" "$repo" "$message"
done
exit 0
