import truststore

# Use the Windows certificate store so HTTPS works behind antivirus or corporate TLS inspection
truststore.inject_into_ssl()
