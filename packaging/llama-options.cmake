# Injected into the llama.cpp CMake build (see .cargo/config.toml).
# chat_killer never downloads models through llama.cpp, so build it without
# OpenSSL: one less system dependency, and ARM cross-builds need no ssl libs.
set(LLAMA_OPENSSL OFF CACHE BOOL "chat_killer: no HTTPS in llama.cpp" FORCE)
