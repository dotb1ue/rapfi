// Build tool. Keep each engine private, including its C++ template instantiations.
// Only the selected entry may initialize engine state or register destructors.
#include <cstdlib>
#include <fstream>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Linker/Linker.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Transforms/IPO/Internalize.h>

using namespace llvm;

[[noreturn]] static void fail(const Twine &message)
{
    errs() << "rapfi: " << message << '\n';
    std::exit(1);
}

// The StringRef prefix API changed names between supported LLVM releases.
static bool startsWith(StringRef text, StringRef prefix)
{
    return text.take_front(prefix.size()) == prefix;
}

static void isolate(Module &module, StringRef entry)
{
    auto *main  = module.getFunction("main");
    auto *ctors = module.getNamedGlobal("llvm.global_ctors");
    if (!main || main->isDeclaration() || !ctors || module.getNamedGlobal("llvm.global_dtors"))
        fail("unsupported engine initialization");

    // Keep constant RTTI shared with the C++ runtime for exceptions crossing the library boundary.
    internalizeModule(module, [](const GlobalValue &value) {
        const auto *data = dyn_cast<GlobalVariable>(&value);
        return data && data->isConstant() && value.isWeakForLinker()
               && (startsWith(value.getName(), "_ZTI") || startsWith(value.getName(), "_ZTS"));
    });
    for (auto &value : module.global_objects()) {
        auto section = value.getSection();
        if (startsWith(section, ".CRT$") || startsWith(section, ".init_array")
            || section.contains("__mod_init_func"))
            fail("unexpected startup hook: " + value.getName());
        if (isa<Function>(value) && !value.isDeclarationForLinker() && !value.hasLocalLinkage())
            fail("unisolated function: " + value.getName());
    }

    auto *run =
        Function::Create(main->getFunctionType(), GlobalValue::ExternalLinkage, entry, module);
    IRBuilder<> builder(BasicBlock::Create(module.getContext(), "entry", run));
    for (auto &operand : ctors->getInitializer()->operands()) {
        auto *init     = cast<Constant>(operand.get());
        auto *priority = dyn_cast<ConstantInt>(init->getAggregateElement(0u));
        auto *fn       = dyn_cast<Function>(init->getAggregateElement(1));
        auto *key      = init->getAggregateElement(2);
        if (!priority || priority->getZExtValue() != 65535 || !fn || !fn->arg_empty())
            fail("unsupported constructor");
        // A keyed constructor may only run if the linker retained its definition.
        if (!key->isNullValue()) {
            // LLVM with typed pointers wraps a global key in an i8* bitcast.
            auto *owner = dyn_cast<GlobalObject>(key->stripPointerCasts());
            if (!owner || !owner->hasLocalLinkage()
                || (owner->hasComdat()
                    && owner->getComdat()->getSelectionKind() != Comdat::NoDeduplicate))
                fail("unresolved constructor key");
        }
        builder.CreateCall(fn);
    }
    ctors->eraseFromParent();
    builder.CreateRet(builder.CreateCall(main, {run->getArg(0), run->getArg(1)}));
    if (verifyModule(module, &errs()))
        fail("invalid engine module");
}

int main(int argc, char **argv)
{
    if (argc != 4)
        fail("expected entry name, input list and output file");

    LLVMContext   context;
    Module        engine(argv[1], context);
    Linker        linker(engine);
    ExitOnError   check("rapfi: ");
    std::ifstream files(argv[2]);
    for (std::string path; std::getline(files, path);) {
        auto buffer = check(errorOrToExpected(MemoryBuffer::getFile(path)));
        if (linker.linkInModule(check(parseBitcodeFile(buffer->getMemBufferRef(), context))))
            fail("cannot link " + path);
    }
    if (!files.eof())
        fail("cannot read input list");
    isolate(engine, argv[1]);

    std::error_code ec;
    raw_fd_ostream  output(argv[3], ec, sys::fs::OF_None);
    if (ec)
        fail(ec.message());
    WriteBitcodeToFile(engine, output);
    output.close();
    if (output.has_error())
        fail("cannot write engine");
}
