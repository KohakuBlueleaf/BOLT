// The entry of every program (docs/getting_started.md, the exit codes): the program's own body runs inside it, and a
// std::exception that reaches it ends the program with one sentence and an exit code, never with an abort.
//     0  the program ran;
//     2  an argument the program does not take (arguments.hpp);
//     3  `PROGRAM: refused: <what>`: the library or the program refused the input (a std::invalid_argument,
//        std::domain_error, std::runtime_error or one of their kin: a scene that is not legal, a file that is missing);
//     4  `PROGRAM: failed: <what>`: another std::exception (a logic error that is not an argument's, any other
//        exception), and a std::bad_alloc as "out of memory under the memory limit".
// An exception that leaves an OpenMP region cannot be caught outside it and reaches std::terminate: the entry's
// terminate handler says the same sentence and returns the same code. The sentence names the stage the program was in
// (the last `begin:` line of progress.hpp) if it said one. Nothing else catches an exception. Header only.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>

#include "arguments.hpp"
#include "progress.hpp"

namespace bolt::setup {

    namespace entry_detail {

        inline std::string& program_name() {
            static std::string name;
            return name;
        }

        // Says the exception pending (the sentence on the error stream) and returns the exit code.
        inline int say_pending() {
            const auto say = [](const char* verdict, const std::string& what) {
                std::fflush(stdout);
                const std::string& stage = current_stage();
                const std::string where = stage.empty() ? "" : " (in the stage: " + stage + ")";
                std::fprintf(stderr, "%s: %s: %s%s\n", program_name().c_str(), verdict, what.c_str(), where.c_str());
            };
            try {
                throw;
            } catch (const std::bad_alloc&) {
                say("failed", "out of memory under the memory limit");
                return 4;
            } catch (const std::invalid_argument& e) {
                say("refused", e.what());
                return 3;
            } catch (const std::domain_error& e) {
                say("refused", e.what());
                return 3;
            } catch (const std::runtime_error& e) {
                say("refused", e.what());
                return 3;
            } catch (const std::exception& e) {
                say("failed", e.what());
                return 4;
            } catch (...) {
                say("failed", "an exception that is not a std::exception");
                return 4;
            }
        }

        // An exception that leaves a parallel region (OpenMP ends the program there, it cannot be caught
        // outside) reaches std::terminate: the same sentence and code, from here.
        [[noreturn]] inline void terminate_with_sentence() {
            if (std::current_exception()) {
                std::_Exit(say_pending());
            }
            std::fflush(stdout);
            std::fprintf(stderr, "%s: failed: the program was ended by the runtime\n", program_name().c_str());
            std::_Exit(4);
        }

    }  // namespace entry_detail

    inline int run_program(int (*body)(int, char**), int argc, char** argv) {
        bool single = false;
        entry_detail::program_name() = arguments_detail::stem_of(argv[0], &single);
        std::set_terminate(entry_detail::terminate_with_sentence);
        try {
            return body(argc, argv);
        } catch (...) {
            return entry_detail::say_pending();
        }
    }

}  // namespace bolt::setup
