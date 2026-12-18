#include "../src/tokenizer.hpp"
#include <iostream>
int main(int argc, char** argv) {
  std::string error;
  auto tok = nemochonk::TekkenTokenizer::Load(argv[1], &error);
  if (!tok) { std::cerr << error << "\n"; return 1; }
  for (int i = 2; i < argc; ++i) {
    auto ids = tok->Encode(argv[i]);
    std::cout << argv[i] << " =>";
    for (auto id : ids) std::cout << " " << id;
    std::cout << " => " << tok->Decode(ids) << "\n";
  }
  return 0;
}
