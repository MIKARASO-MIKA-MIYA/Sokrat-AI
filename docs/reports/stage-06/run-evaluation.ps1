param([Parameter(Mandatory=$true)][string]$Tag,[Parameter(Mandatory=$true)][string]$Label,[string]$EvalSet='holdout.json')
$ErrorActionPreference='Stop'
$repo=(Get-Location).Path
$log="$repo/docs/reports/stage-06/logs"
$name="sokrat06-$Label"
$watch=[Diagnostics.Stopwatch]::StartNew()
$launch=@('run','--pull=never','-d','--name',$name,'--platform','linux/amd64','--network','none','--cpus','4','--memory','8g','--memory-swap','8g','--read-only','--tmpfs','/tmp:size=512m','-e','LLAMA_URL=http://127.0.0.1:8082','-e','PYTHONUNBUFFERED=1','--mount',"type=bind,source=$repo,target=/audit,readonly",$Tag)
"docker $($launch -join ' ')" > "$log/$Label.command.log"
& docker @launch
if($LASTEXITCODE){throw 'Cannot start evaluator container'}
try {
 docker inspect --format '{{.Image}} {{.HostConfig.NetworkMode}} {{.HostConfig.NanoCpus}} {{.HostConfig.Memory}} {{.State.StartedAt}}' $name | Tee-Object -Append "$log/$Label.command.log"
 "docker exec -e PYTHONPATH=/srv/tutor -e EVAL_SET=$EvalSet $name python3 -uB /audit/docs/reports/stage-06/evaluate.py" | Tee-Object -Append "$log/$Label.command.log"
 docker exec -e PYTHONPATH=/srv/tutor -e "EVAL_SET=$EvalSet" $name python3 -uB /audit/docs/reports/stage-06/evaluate.py > "$log/$Label.jsonl" 2> "$log/$Label.stderr.log"
 $code=$LASTEXITCODE
 "exit=$code wall_s=$($watch.Elapsed.TotalSeconds)" | Tee-Object -Append "$log/$Label.command.log"
 Get-Content "$log/$Label.jsonl" -Tail 1
 if($code){throw 'Evaluator failed'}
} finally{
 docker logs --timestamps $name *> "$log/$Label.docker.log"
 docker stop $name | Out-Null
}
