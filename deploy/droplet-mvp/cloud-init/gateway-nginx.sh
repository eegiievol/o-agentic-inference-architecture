#!/bin/bash
# cloud-init user-data for CPU gateway droplet (nginx OpenAI-compatible router)
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

GATEWAY_PORT="${gateway_port}"
NVIDIA_UPSTREAMS="${nvidia_upstreams}"
AMD_UPSTREAMS="${amd_upstreams}"

LOG=/var/log/inference-gateway-setup.log
exec > >(tee -a "$LOG") 2>&1
echo "=== gateway setup $(date -Is) ==="

apt-get update -y
apt-get install -y nginx curl

mkdir -p /etc/nginx/upstreams

cat >/etc/nginx/upstreams/nvidia.conf <<EOF
${NVIDIA_UPSTREAMS}
EOF

cat >/etc/nginx/upstreams/amd.conf <<EOF
${AMD_UPSTREAMS}
EOF

cat >/etc/nginx/sites-available/inference-gateway <<NGINX
upstream pool_nvidia {
    least_conn;
    include /etc/nginx/upstreams/nvidia.conf;
}

upstream pool_amd {
    least_conn;
    include /etc/nginx/upstreams/amd.conf;
}

server {
    listen ${GATEWAY_PORT};
    server_name _;
    client_max_body_size 50m;

    location /health {
        return 200 "ok\n";
        add_header Content-Type text/plain;
    }

    location /v1/models {
        default_type application/json;
        return 200 '{"object":"list","data":[{"id":"dense-nvidia","object":"model"},{"id":"dense-amd","object":"model"}]}';
    }

    # Route by path prefix (reliable without JSON parsing)
    location /nvidia/ {
        rewrite ^/nvidia/(.*)$ /\$1 break;
        proxy_http_version 1.1;
        proxy_set_header Host \$host;
        proxy_set_header Connection "";
        proxy_read_timeout 600s;
        proxy_pass http://pool_nvidia;
    }

    location /amd/ {
        rewrite ^/amd/(.*)$ /\$1 break;
        proxy_http_version 1.1;
        proxy_set_header Host \$host;
        proxy_set_header Connection "";
        proxy_read_timeout 600s;
        proxy_pass http://pool_amd;
    }

    # Default + header override: X-Model-Pool: amd|nvidia
    location /v1/ {
        set \$pool pool_nvidia;
        if (\$http_x_model_pool = "amd") { set \$pool pool_amd; }
        if (\$http_x_model_pool = "nvidia") { set \$pool pool_nvidia; }

        proxy_http_version 1.1;
        proxy_set_header Host \$host;
        proxy_set_header Connection "";
        proxy_read_timeout 600s;
        proxy_pass http://\$pool;
    }
}
NGINX

ln -sf /etc/nginx/sites-available/inference-gateway /etc/nginx/sites-enabled/
rm -f /etc/nginx/sites-enabled/default
nginx -t
systemctl enable nginx
systemctl restart nginx

echo "=== gateway :${GATEWAY_PORT} — use /nvidia/v1/... or /amd/v1/... or X-Model-Pool header ==="
