#!/bin/bash
set -euo pipefail
OUT=${1:?usage: make_test_pki.sh OUT_DIR}
mkdir -p "$OUT"
cd "$OUT"
cat > pki.cnf <<'CNF'
[req]
distinguished_name=dn
prompt=no
[dn]
CN=Test Signer Root CA
O=Test
[v3_ca]
basicConstraints=critical,CA:TRUE
keyUsage=critical,keyCertSign,cRLSign
subjectKeyIdentifier=hash
[v3_leaf]
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature
extendedKeyUsage=emailProtection
subjectKeyIdentifier=hash
authorityKeyIdentifier=keyid
CNF
openssl ecparam -name prime256v1 -genkey -noout -out signer_ca.key
openssl req -new -x509 -key signer_ca.key -out signer_ca.pem -days 3650 -config pki.cnf -extensions v3_ca
openssl ecparam -name prime256v1 -genkey -noout -out signer_leaf_ec.key
openssl pkcs8 -topk8 -nocrypt -in signer_leaf_ec.key -out signer_leaf.key
openssl req -new -key signer_leaf_ec.key -out signer_leaf.csr -subj "/CN=Test Signer/O=Test"
openssl x509 -req -in signer_leaf.csr -CA signer_ca.pem -CAkey signer_ca.key -CAcreateserial \
  -out signer_leaf.pem -days 3650 -extfile pki.cnf -extensions v3_leaf
cat signer_leaf.pem signer_ca.pem > signer_chain.pem
cp signer_ca.pem trust_anchors.pem
rm -f signer_leaf.csr signer_ca.srl signer_leaf_ec.key
echo "cert:          $OUT/signer_chain.pem"
echo "key:           $OUT/signer_leaf.key"
echo "trust_anchors: $OUT/trust_anchors.pem"
