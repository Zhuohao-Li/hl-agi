// The deployment recipes only use vector StdArc inputs and these four exact
// invocations. Unsupported options fail instead of silently changing the graph.
#include <memory>
#include <string>

#include <fst/arcsort.h>
#include <fst/const-fst.h>
#include <fst/project.h>
#include <fst/script/compile-impl.h>

int fst_main(int argc, char** argv) {
  using Arc = fst::StdArc;
  using Vec = fst::VectorFst<Arc>;
  std::string name = argv[0];
  name.erase(0, name.rfind('/') + 1);
  if (argc < 2) return 2;
  std::string opt = argv[1];
  if (name == "fstcompile" && argc == 3 && opt == "-") {
    fst::FstCompiler<Arc> compile(std::cin, "stdin", nullptr, nullptr, nullptr,
                                  false, false, false, false);
    const Vec& out = compile.Fst();
    return out.Properties(fst::kError, true) || !out.Write(argv[2]);
  }
  if (name == "fstproject" && argc == 4 && opt == "--project_type=output") {
    std::unique_ptr<Vec> in(Vec::Read(argv[2]));
    if (!in) return 1;
    fst::Project(in.get(), fst::ProjectType::OUTPUT);
    return !in->Write(argv[3]);
  }
  if (argc != 2) return 2;
  if (name == "fstarcsort" && opt == "--sort_type=ilabel") {
    std::unique_ptr<Vec> in(Vec::Read(std::cin, fst::FstReadOptions("stdin")));
    if (!in) return 1;
    fst::ArcSort(in.get(), fst::ILabelCompare<Arc>());
    return !in->Write(std::cout, fst::FstWriteOptions("stdout"));
  }
  if (name == "fstconvert" && opt == "--fst_type=const") {
    std::unique_ptr<Vec> in(Vec::Read(std::cin, fst::FstReadOptions("stdin")));
    if (!in) return 1;
    fst::ConstFst<Arc> out(*in);
    return !out.Write(std::cout, fst::FstWriteOptions("stdout"));
  }
  return 2;
}
