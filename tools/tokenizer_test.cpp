#include "../src/tokenizer.hpp"
#include <fstream>
#include <iostream>
#include <sstream>

int main(int argc, char** argv) {
  std::string error;
  auto tok = nemochonk::TekkenTokenizer::Load(argv[1], &error);
  if (!tok) {
    std::cerr << error << "\n";
    return 1;
  }
  for (int i = 2; i < argc; ++i) {
    std::string text = argv[i];
    if (!text.empty() && text[0] == '@') {
      std::ifstream in(text.substr(1), std::ios::binary);
      std::ostringstream out;
      out << in.rdbuf();
      text = out.str();
      const auto ids = tok->Encode(text);
      std::cout << "file " << text.size() << " bytes tokens=" << ids.size()
                << "\n";
      continue;
    }
    const auto ids = tok->Encode(text);
    std::cout << text << " =>";
    for (auto id : ids) std::cout << " " << id;
    std::cout << " => " << tok->Decode(ids) << "\n";
  }
  return 0;
}
