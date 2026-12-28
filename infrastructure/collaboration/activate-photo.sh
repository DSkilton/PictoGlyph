#!/usr/bin/env bash
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    echo 'From the pilot checkout run source infrastructure/collaboration/activate-photo.sh' >&2
    exit 2
fi

_pgphoto_compose() (
    local name=$1
    shift
    if [[ $name == base ]]; then
        pgcompose "$@"
    else
        [[ $name =~ ^release-[A-Za-z0-9]+$ ]] || exit 1
        local release="$HOME/pictoglyph-msc-releases/$name"
        export COLLAB_FINDINGS_DIR="$release/findings" COLLAB_MODEL_DIR="$release/model"
        pgcompose -f compose.collaboration.findings.yml -f compose.collaboration.recognition.yml -f "$release/images.yml" "$@"
    fi
)

pgphoto() (
    local state="$HOME/pictoglyph-msc-releases"
    [[ -f $state/current && ! -e $state/pending ]] || { echo 'No active Photo release. Check pgphoto_release status.' >&2; exit 1; }
    _pgphoto_compose "$(<"$state/current")" "$@"
)

_pgphoto_validate_files() {
    python3 - "$1" "$2" <<'PY'
import hashlib, json, os, sys
from pathlib import Path

def read(directory, name, limit):
    path = Path(directory) / name
    if path.is_symlink() or not path.is_file() or not 0 < path.stat().st_size <= limit:
        raise SystemExit(f"Missing or invalid {name}")
    return path.read_bytes()

def fingerprint(data, variable):
    actual = hashlib.sha256(data).hexdigest()
    if os.getenv(variable) and actual != os.getenv(variable):
        raise SystemExit(f"Digest differs from {variable}")
    return actual

report = read(sys.argv[1], "approved.json", 1024**2)
report_hash = fingerprint(report, "PG_EXPECTED_REPORT_SHA256")
data = json.loads(report)
if data.get("schemaVersion") != 1 or any(not isinstance(data.get(k), t) for k,t in (
        ("studies",list),("studyReport",dict),("kuRoSummary",dict),("kuRoCases",list),("archive",list))):
    raise SystemExit("Unexpected findings format")
metadata = json.loads(read(sys.argv[2], "model.json", 1024**2))
model = fingerprint(read(sys.argv[2], "model.onnx", 128*1024**2), "PG_EXPECTED_MODEL_SHA256")
labels = metadata.get("labels")
if (metadata.get("modelSha256") != model or metadata.get("format") != "pictoglyph-glyphcnn-rgb64-v1"
        or metadata.get("script") != "Hiragana" or not isinstance(labels,list) or not 3 <= len(labels) <= 4096
        or not all(isinstance(s,str) and s.strip() for s in labels) or sorted(set(labels)) != labels):
    raise SystemExit("Model digest or label metadata is invalid")
print(model[:16], len(labels), report_hash)
PY
}

_pgphoto_validate_config() {
    python3 -c '
import json,os,sys
cfg=json.load(sys.stdin)
s=cfg["services"]
b,r=s["backend"],s["recogniser"]
p=s["gateway"]["ports"]
env=b["environment"]
def mounted(service,source,target):
    return any(v.get("type")=="bind" and v.get("source")==source and v.get("target")==target
               and v.get("read_only") is True for v in service["volumes"])
if not (cfg["name"]=="pictoglyph-academic-pilot"
        and len(p)==1 and p[0]["host_ip"]=="127.0.0.1" and str(p[0]["published"])=="8090" and str(p[0]["target"])=="8080"
        and all(not service.get("ports") for key,service in s.items() if key!="gateway")
        and {"data","edge","recognition"}<=set(b["networks"]) and set(r["networks"])=={"recognition"}
        and cfg["networks"]["recognition"]["internal"] and cfg["networks"]["data"]["internal"]
        and str(env["COLLAB_COOKIE_SECURE"]).lower()=="true" and str(env["COLLAB_RECOGNITION_ENABLED"]).lower()=="true"
        and env["COLLAB_FINDINGS_FILE"]=="/run/pictoglyph-research/approved.json"
        and mounted(b,os.environ["COLLAB_FINDINGS_DIR"],"/run/pictoglyph-research")
        and mounted(r,os.environ["COLLAB_MODEL_DIR"],"/model")):
    raise SystemExit("Unexpected project, network, mount or gateway settings")'
}

_pgphoto_preflight() (
    set -o pipefail
    export COLLAB_FINDINGS_DIR="$1/findings" COLLAB_MODEL_DIR="$1/model"
    pgcompose -f compose.collaboration.findings.yml -f compose.collaboration.recognition.yml config --format json | _pgphoto_validate_config || exit 1
    local service
    for service in database backend gateway; do
        pgcompose ps --status running -q "$service" | grep -Eq '^[[:xdigit:]]{12,64}$' || { echo "Missing running service $service" >&2; exit 1; }
    done
)

_pgphoto_model_ready() {
    local attempt
    for attempt in {1..25}; do
        if _pgphoto_compose "$1" exec -T recogniser python -c '
import json,sys,urllib.request
m=json.load(urllib.request.urlopen("http://127.0.0.1:8091/model",timeout=3))
sys.exit(0 if m.get("ready") is True and m.get("model")=="GlyphCNN" and m.get("script")=="Hiragana"
         and m.get("version")==sys.argv[1] and m.get("classes")==int(sys.argv[2]) else 1)' "$2" "$3" >/dev/null 2>&1; then return 0; fi
        sleep 2
    done
    echo 'The recogniser did not load the expected model.' >&2
    return 1
}

_pgphoto_web_ready() {
    local attempt base=http://127.0.0.1:8090
    for attempt in {1..45}; do
        if [[ $(curl -q --max-time 3 -fs "$base/healthz") == ok ]] &&
           [[ $(curl -q --max-time 3 -s -o /dev/null -w '%{http_code}' "$base/api/auth/capabilities") == 200 ]] &&
           [[ $(curl -q --max-time 3 -s -o /dev/null -w '%{http_code}' "$base/api/catalogue/findings") == 401 ]] &&
           [[ $(curl -q --max-time 3 -s -o /dev/null -w '%{http_code}' "$base/api/catalogue/recogniser") == 401 ]]; then return 0; fi
        sleep 2
    done
    echo 'Gateway or account protection checks failed.' >&2
    return 1
}

pgphoto_release() (
    set -uo pipefail
    umask 077
    local action=${1:-check} state="$HOME/pictoglyph-msc-releases" incoming="${PG_PHOTO_INCOMING:-$HOME/pictoglyph-msc-incoming}"
    local name dir current=base signature version classes report_hash pending service
    type pgcompose >/dev/null 2>&1 && [[ -f compose.collaboration.recognition.yml ]] || {
        echo 'Use the original pilot shell and pgcompose from the academic repository root.' >&2; exit 1; }
    if [[ -f $state/current ]]; then current=$(<"$state/current"); fi
    case "$action" in
        status)
            echo "Current release $current"
            if [[ -f $state/pending ]]; then echo 'An incomplete activation needs pgphoto_release rollback.'; fi
            exit 0 ;;
        check|install)
            [[ ! -e $state/pending ]] || { echo 'Resolve the pending activation with pgphoto_release rollback.' >&2; exit 1; }
            signature=$(_pgphoto_validate_files "$incoming" "$incoming") || exit 1
            read -r version classes report_hash <<< "$signature"
            _pgphoto_preflight "$state/preflight" || exit 1
            echo "Checked pilot configuration and model $version with $classes labels."
            if [[ $action == check ]]; then exit 0; fi
            mkdir -p "$state" || exit 1
            dir=$(mktemp -d "$state/release-XXXXXXXXXX") || exit 1
            name=${dir##*/}
            printf '%s\n' "$current" > "$dir/previous" || exit 1
            sudo install -d -m 0750 -o "$(id -u)" -g 10001 "$dir/model" "$dir/findings" || exit 1
            sudo install -m 0640 -o "$(id -u)" -g 10001 "$incoming/approved.json" "$dir/findings/approved.json" || exit 1
            sudo install -m 0640 -o "$(id -u)" -g 10001 "$incoming/model.json" "$incoming/model.onnx" "$dir/model/" || exit 1
            [[ $(_pgphoto_validate_files "$dir/findings" "$dir/model") == "$signature" ]] || exit 1
            printf 'services:\n' > "$dir/images.yml" || exit 1
            for service in recogniser backend gateway; do
                printf '  %s:\n    image: pictoglyph-academic-pilot-%s:%s\n' "$service" "$service" "$name" >> "$dir/images.yml" || exit 1
            done
            _pgphoto_compose "$name" build recogniser backend gateway || exit 1
            (set -C; printf '%s\n' "$name" > "$state/pending") || exit 1
            echo 'If activation stops here, run pgphoto_release rollback in this shell.'
            _pgphoto_compose "$name" up -d --no-deps --no-build --pull never recogniser || exit 1
            _pgphoto_model_ready "$name" "$version" "$classes" || exit 1 ;;
        rollback)
            pgcompose config --format json | python3 -c '
import json, sys
cfg = json.load(sys.stdin)
ports = cfg["services"]["gateway"]["ports"]
sys.exit(0 if cfg["name"]=="pictoglyph-academic-pilot" and len(ports)==1 and ports[0]["host_ip"]=="127.0.0.1"
         and str(ports[0]["published"])=="8090" else 1)' || exit 1
            if [[ -f $state/pending ]]; then pending=$(<"$state/pending"); else pending=$current; fi
            [[ $pending =~ ^release-[A-Za-z0-9]+$ && -f $state/$pending/previous ]] || { echo 'No earlier release recorded.' >&2; exit 1; }
            name=$(<"$state/$pending/previous")
            if [[ $name == base ]]; then
                _pgphoto_compose "$pending" stop recogniser || exit 1
            else
                [[ $name =~ ^release-[A-Za-z0-9]+$ ]] || exit 1
                dir="$state/$name"
                signature=$(PG_EXPECTED_REPORT_SHA256= PG_EXPECTED_MODEL_SHA256= _pgphoto_validate_files "$dir/findings" "$dir/model") || exit 1
                read -r version classes report_hash <<< "$signature"
                _pgphoto_compose "$name" up -d --no-deps --no-build --pull never recogniser || exit 1
                _pgphoto_model_ready "$name" "$version" "$classes" || exit 1
            fi ;;
        *) echo 'Use pgphoto_release check, install, status or rollback.' >&2; exit 2 ;;
    esac
    _pgphoto_compose "$name" up -d --no-deps --no-build --pull never --force-recreate backend gateway || exit 1
    _pgphoto_web_ready || exit 1
    if [[ $name != base ]]; then
        _pgphoto_compose "$name" exec -T backend sha256sum /run/pictoglyph-research/approved.json | grep -q "^$report_hash " || exit 1
    fi
    printf '%s\n' "$name" > "$state/next" && mv -f "$state/next" "$state/current" && rm -f "$state/pending" || exit 1
    echo "Active release $name. Use pgphoto ps, then check the signed-in Photo and Research findings pages."
)
