# Native plugins

Each unit lists its source files in muxrt-plugin.json. Device crates implement the device-api contract. The CUDA provider is the first release target. The optional Intel provider remains experimental. LLM execution headers and operators are independently reusable by native workers. The product inventory lives in [composition.json](../products/muxrt/composition.json).
