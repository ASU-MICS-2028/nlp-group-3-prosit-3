#!/usr/bin/env bash
# GPU box on EC2 for training (fallback while Modal is being set up).
#
#   scripts/ec2_gpu.sh check            # quotas, availability, AMI, no changes made
#   scripts/ec2_gpu.sh launch           # creates key pair, security group, instance (asks first)
#   scripts/ec2_gpu.sh status | ssh | stop | start | terminate
#
# Env overrides: AWS_PROFILE (default ashesi-dev), AWS_REGION (us-east-1),
# TYPE (g6.xlarge), DISK_GB (150), SPOT=1 for a spot instance, IDLE_MIN (60).
#
# The instance stops itself after IDLE_MIN minutes with no SSH session and no
# python process, so a forgotten box doesn't bill all night. Stopped = no GPU
# charges, only the disk (~$12/month for 150 GB gp3).
set -euo pipefail

export AWS_PROFILE="${AWS_PROFILE:-ashesi-dev}"
export AWS_REGION="${AWS_REGION:-us-east-1}"
TYPE="${TYPE:-g6.xlarge}"
DISK_GB="${DISK_GB:-150}"
SPOT="${SPOT:-0}"
IDLE_MIN="${IDLE_MIN:-60}"
NAME="ayamra-asr-gpu"
KEY_NAME="ayamra-asr-gpu"
KEY_FILE="$HOME/.ssh/${KEY_NAME}.pem"
SG_NAME="ayamra-asr-gpu-ssh"

aws_() { aws --output text "$@"; }

instance_id() {
  aws_ ec2 describe-instances \
    --filters "Name=tag:Name,Values=$NAME" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
    --query 'Reservations[].Instances[0].InstanceId' | head -n1 | tr -d '[:space:]'
}

ami_id() {
  aws_ ec2 describe-images --owners amazon \
    --filters "Name=name,Values=Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*" "Name=state,Values=available" \
    --query 'sort_by(Images,&CreationDate)[-1].[ImageId,Name]'
}

cmd_check() {
  echo "== Account ($AWS_PROFILE, $AWS_REGION)"
  aws_ sts get-caller-identity --query '[Account,Arn]'
  echo
  echo "== GPU vCPU quotas (g6/g5/g4dn .xlarge need 4 vCPUs)"
  printf "On-demand G and VT: "
  aws_ service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA --query 'Quota.Value' 2>/dev/null || echo "unknown"
  printf "Spot G and VT:      "
  aws_ service-quotas get-service-quota --service-code ec2 --quota-code L-3819A6DF --query 'Quota.Value' 2>/dev/null || echo "unknown"
  echo
  echo "== Availability zones offering each type"
  for t in g6.xlarge g5.xlarge g4dn.xlarge; do
    printf "%-12s " "$t"
    aws_ ec2 describe-instance-type-offerings --location-type availability-zone \
      --filters "Name=instance-type,Values=$t" --query 'InstanceTypeOfferings[].Location' | tr '\t' ' '
  done
  echo
  echo "== AMI"
  ami_id
  echo
  echo "== Existing $NAME instance"
  local id; id="$(instance_id)"; echo "${id:-none}"
}

cmd_launch() {
  if [ -n "$(instance_id)" ]; then echo "Already exists: $(instance_id). Use start/ssh."; exit 1; fi
  read -r AMI AMI_NAME <<<"$(ami_id | tr '\t' ' ')"
  local myip; myip="$(curl -s https://checkip.amazonaws.com)"
  echo "About to launch:"
  echo "  type      $TYPE $( [ "$SPOT" = 1 ] && echo '(SPOT)')"
  echo "  AMI       $AMI  $AMI_NAME"
  echo "  disk      ${DISK_GB} GB gp3"
  echo "  SSH from  $myip/32 only"
  echo "  auto-stop after ${IDLE_MIN} idle minutes"
  read -r -p "Launch? This starts hourly billing. [y/N] " ok
  [ "$ok" = "y" ] || { echo "Cancelled."; exit 0; }

  if ! aws ec2 describe-key-pairs --key-names "$KEY_NAME" >/dev/null 2>&1; then
    mkdir -p "$HOME/.ssh"
    aws_ ec2 create-key-pair --key-name "$KEY_NAME" --query KeyMaterial > "$KEY_FILE"
    chmod 400 "$KEY_FILE"
    echo "Key saved to $KEY_FILE"
  fi

  local vpc sg
  vpc="$(aws_ ec2 describe-vpcs --filters Name=is-default,Values=true --query 'Vpcs[0].VpcId')"
  sg="$(aws_ ec2 describe-security-groups --filters "Name=group-name,Values=$SG_NAME" "Name=vpc-id,Values=$vpc" --query 'SecurityGroups[0].GroupId')"
  if [ "$sg" = "None" ] || [ -z "$sg" ]; then
    sg="$(aws_ ec2 create-security-group --group-name "$SG_NAME" --description "SSH for $NAME" --vpc-id "$vpc" --query GroupId)"
  fi
  aws ec2 authorize-security-group-ingress --group-id "$sg" --protocol tcp --port 22 --cidr "$myip/32" >/dev/null 2>&1 || true

  local userdata
  userdata="$(cat <<EOF
#!/bin/bash
cat > /usr/local/bin/idle-stop <<'S'
#!/bin/bash
F=/var/run/idle-count
if [ "\$(who | wc -l)" -eq 0 ] && ! pgrep -f python >/dev/null; then
  n=\$(( \$(cat \$F 2>/dev/null || echo 0) + 1 )); echo \$n > \$F
  [ \$n -ge $(( IDLE_MIN / 10 )) ] && shutdown -h now
else
  echo 0 > \$F
fi
S
chmod +x /usr/local/bin/idle-stop
echo "*/10 * * * * root /usr/local/bin/idle-stop" > /etc/cron.d/idle-stop
EOF
)"

  local market=()
  [ "$SPOT" = 1 ] && market=(--instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=persistent,InstanceInterruptionBehavior=stop}')

  local id
  id="$(aws_ ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" --key-name "$KEY_NAME" \
    --security-group-ids "$sg" \
    --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=$DISK_GB,VolumeType=gp3,DeleteOnTermination=true}" \
    --instance-initiated-shutdown-behavior stop \
    --user-data "$userdata" \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME},{Key=project,Value=ayamra-asr}]" \
    "${market[@]}" --query 'Instances[0].InstanceId')"
  echo "Launched $id, waiting for it to run..."
  aws ec2 wait instance-running --instance-ids "$id"
  cmd_status
  echo "Connect with: scripts/ec2_gpu.sh ssh   (give it ~1 min for SSH to come up)"
}

cmd_status() {
  local id; id="$(instance_id)"; [ -n "$id" ] || { echo "No $NAME instance."; return; }
  aws_ ec2 describe-instances --instance-ids "$id" \
    --query 'Reservations[0].Instances[0].[InstanceId,InstanceType,State.Name,PublicIpAddress]'
}

cmd_ssh() {
  local id ip; id="$(instance_id)"
  ip="$(aws_ ec2 describe-instances --instance-ids "$id" --query 'Reservations[0].Instances[0].PublicIpAddress')"
  ssh -i "$KEY_FILE" -o StrictHostKeyChecking=accept-new "ubuntu@$ip"
}

cmd_stop()  { aws ec2 stop-instances  --instance-ids "$(instance_id)" >/dev/null && echo "Stopping (GPU billing ends)."; }
cmd_start() { aws ec2 start-instances --instance-ids "$(instance_id)" >/dev/null && aws ec2 wait instance-running --instance-ids "$(instance_id)" && cmd_status; }

cmd_terminate() {
  local id; id="$(instance_id)"
  read -r -p "Terminate $id? Its disk and everything on it is deleted. [y/N] " ok
  [ "$ok" = "y" ] && aws ec2 terminate-instances --instance-ids "$id" >/dev/null && echo "Terminating $id."
}

case "${1:-check}" in
  check) cmd_check ;; launch) cmd_launch ;; status) cmd_status ;; ssh) cmd_ssh ;;
  stop) cmd_stop ;; start) cmd_start ;; terminate) cmd_terminate ;;
  *) sed -n '2,13p' "$0"; exit 1 ;;
esac
