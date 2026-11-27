# Deploy Jevlet on AWS

This workflow installs the FastAPI dashboard and a calibrated checkpoint running locally on CPU on a dedicated Ubuntu EC2 instance. The default is `t3.medium` with a 40 GiB encrypted gp3 disk in `ap-south-1`. The CloudFormation stack provisions an Elastic IP, a public subnet and security group, operator-restricted SSH, and IMDSv2. Nginx serves HTTPS and asks for operator credentials. Certbot uses Cloudflare DNS-01 and reloads Nginx on renewal.

## One-time setup

1. Install AWS CLI v2 and sign in to the new AWS account with credentials that can manage CloudFormation, EC2 networking and key pairs, and read the public Ubuntu AMI parameter. [AWS CLI installation](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html)
2. Create or import an EC2 SSH key in the region you will deploy to. Set `SSH_PRIVATE_KEY` to the absolute private key path and `ADMIN_CIDR` to your public IPv4 followed by `/32`.
3. Create a Cloudflare API token limited to `hitanshu.xyz` with **Zone → Zone → Read** and **Zone → DNS → Edit**. Hostinger can remain the registrar. Cloudflare already serves the authoritative nameservers. [Cloudflare API tokens](https://developers.cloudflare.com/fundamentals/api/get-started/create-token/)
4. Copy the trained checkpoint to the computer running the deployment. Follow [Checkpoint and inference](#checkpoint-and-inference) for the required files.

A new key pair can be imported from your local SSH public key:

```sh
ssh-keygen -t ed25519 -f "$HOME/.ssh/jevlet-deploy"
aws ec2 import-key-pair --region ap-south-1 --key-name jevlet-deploy \
  --public-key-material "fileb://$HOME/.ssh/jevlet-deploy.pub"
```

Load a passphrase-protected key into your SSH agent before running the script.

## Provision and publish

Run from a Linux checkout with Bash, Git, OpenSSH, Python 3, and curl.

```sh
git clone https://github.com/Indra55/dl_project.git
cd dl_project
cp deploy/aws/config.example deploy/aws/production.local
chmod 600 deploy/aws/production.local
${EDITOR:-nano} deploy/aws/production.local
```

Fill the blank values. Generate a unique operator password with `openssl rand -hex 16`. Use the config's hostnames when registering external callbacks.

```sh
./deploy/aws/deploy.sh plan deploy/aws/production.local
./deploy/aws/deploy.sh prepare deploy/aws/production.local
./deploy/aws/deploy.sh dns-plan deploy/aws/production.local
./deploy/aws/deploy.sh publish deploy/aws/production.local
./deploy/aws/deploy.sh verify deploy/aws/production.local
```

`plan` is optional and creates an unexecuted change set. `prepare` applies the stack, uploads the Git release and model, installs the services, and checks the new HTTPS origin directly using the configured hostname. You can run it again to deploy an update. It uses the committed checkout by default. Use `prepare deploy/aws/production.local --worktree` if you want to deploy local, uncommitted changes.

`publish` checks the origin again and then writes the selected Cloudflare DNS-only record. `--replace-dns` authorizes replacing a conflicting address record and saves the old record settings beside your private config. Review `dns-plan` before using it. To roll back DNS, restore those exact records in Cloudflare and remove any newly created records you intend to withdraw. [Cloudflare wildcard DNS](https://developers.cloudflare.com/dns/manage-dns-records/reference/wildcard-dns-records/)

`verify` checks public DNS resolves to the stack's Elastic IP and then probes the application over TLS. `ssh` opens the configured EC2 host. Checkpoints persist in the installed release directories. CloudFormation retains the encrypted EBS volume on instance termination; it incurs storage charges until removed. The EC2 instance, storage, and public IP are billable AWS resources.

## Checkpoint and inference

`prepare` uploads the contents of `CHECKPOINT_DIR` separately from the Git archive. It defaults to the calibrated `checkpoints/multilabel-banking` directory on your computer. A fresh Git clone needs a copy of that checkpoint or an absolute path to another calibrated checkpoint. The bundle includes the weights, encoder and tokenizer, metadata, calibration, and dataset catalogue. Set `JEVLET_RESULTS_FILE` if you have the matching evaluation JSON and want the dashboard to display it. The installer verifies the model checksum before starting the container.

After publishing, open `https://jevlet.hitanshu.xyz` with the operator credentials. `verify` checks that the checkpoint reports calibrated CPU inference and submits a real example to the prediction endpoint. The dashboard uses the uploaded model weights and serves all of its assets from the same origin. Keep an off-instance copy of the checkpoint and matching evaluation JSON so you can recreate the service.

```sh
cd /opt/jevlet/current
sudo docker compose -p jevlet --env-file .deploy.env -f deploy/aws/compose.yml logs --tail=100 lab
sudo certbot renew --cert-name jevlet-production --dry-run
```
