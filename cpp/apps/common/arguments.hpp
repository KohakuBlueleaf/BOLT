// The arguments of a program (docs/getting_started.md): one place that every program under apps/ calls
// before it reads an argument, so that an argument the program does not take is refused, never ignored.
//
// The order of a command line, stated once:
//     NAME [--dtype=fp32|fp64] [--numerics=FILE] POSITIONAL ... [key=value ...]
// `--dtype=` is the launcher's and must be the first argument; `--numerics=` is the program's (numerics_from_args)
// and must be the first argument after it. The positional arguments and the keys follow, in any mixture.
//
// A command line is refused (with one sentence and the program's usage, on the error stream) when it holds
//   (1) an argument that begins with `--` and is not taken where it stands: `--numerics=` or `--dtype=` anywhere
//       but its place (the sentence gives the corrected command line), or any other `--name` the program does
//       not take;
//   (2) a `key=value` whose key the program does not know (the sentence names the nearest known keys);
//   (3) more positional arguments than the program takes.
// Header only, free of the real type: one source for the programs of both types.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace bolt::setup {

    // What a program takes. `usage` is what follows `[--numerics=FILE]` in its usage line; `most` the most
    // positional arguments (the program's own check says how few); `keys` the keys it takes (a `key=value`
    // argument with any other key is refused; none: no key at all); `options` its own `--name=VALUE` options,
    // names without the dashes (taken wherever they stand); `numerics` false for a program that reads no
    // numerics file (`--numerics=` is then an option it does not take).
    struct ArgumentSpec {
        std::string usage;
        std::size_t most;
        std::vector<std::string> keys;
        std::vector<std::string> options;
        bool numerics;

        ArgumentSpec(std::string usage_text, std::size_t most_positional, std::vector<std::string> key_names,
                     std::vector<std::string> own_options = {}, bool reads_numerics = true)
            : usage(std::move(usage_text)), most(most_positional), keys(std::move(key_names)),
              options(std::move(own_options)), numerics(reads_numerics) {}
    };

    struct Arguments {
        std::vector<std::string> positional;
        // The keys in the order given (a key may be given more than once) and the last value of each.
        std::vector<std::pair<std::string, std::string>> given;
        std::map<std::string, std::string> keys;
        // The values of the program's own `--name=VALUE` options (the last of each).
        std::map<std::string, std::string> options;
    };

    // The exit codes, said in every usage text (docs/getting_started.md; entry.hpp gives 3 and 4).
    inline const char* exit_codes_text() {
        return "exit codes: 0 ran; 2 an argument the program does not take; 3 refused (the scene or file is not legal "
               "or "
               "missing: `refused: ...`); 4 failed (`failed: ...`, out of memory included)";
    }

    namespace arguments_detail {

        // The program's name: the base name of its path without the type's suffix; `dtype` the suffix ("fp32" or
        // "fp64"; empty if the program was started by a path without one).
        inline std::string stem_of(const char* argv0, std::string* dtype) {
            std::string s = argv0;
            const std::size_t slash = s.rfind('/');
            s = slash == std::string::npos ? s : s.substr(slash + 1);
            dtype->clear();
            for (const char* suffix : {".fp64", ".fp32"}) {
                const std::string t = suffix;
                if (s.size() > t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0) {
                    *dtype = t.substr(1);
                    s.erase(s.size() - t.size());
                }
            }
            return s;
        }

        // `word=...` with a word that is an identifier: a key. Anything else with an `=` (a path) is positional.
        inline bool is_key(const std::string& a, std::string* key) {
            const std::size_t eq = a.find('=');
            if (eq == std::string::npos || eq == 0) {
                return false;
            }
            for (std::size_t i = 0; i < eq; ++i) {
                const char c = a[i];
                const bool letter = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
                if (!(letter || (i > 0 && c >= '0' && c <= '9'))) {
                    return false;
                }
            }
            *key = a.substr(0, eq);
            return true;
        }

        inline std::size_t edit_distance(const std::string& a, const std::string& b) {
            std::vector<std::size_t> row(b.size() + 1);
            for (std::size_t j = 0; j <= b.size(); ++j) {
                row[j] = j;
            }
            for (std::size_t i = 1; i <= a.size(); ++i) {
                std::size_t diagonal = row[0];
                row[0] = i;
                for (std::size_t j = 1; j <= b.size(); ++j) {
                    const std::size_t above = row[j];
                    row[j] = std::min({row[j] + 1, row[j - 1] + 1, diagonal + (a[i - 1] == b[j - 1] ? 0 : 1)});
                    diagonal = above;
                }
            }
            return row[b.size()];
        }

        // The command line with the argument `skip` taken out and `first` put first, as the user types it (the
        // type the program runs in is named when the program knows it).
        inline std::string corrected_line(const std::string& stem, const std::string& dtype, const std::string& first,
                                          int argc, char** argv, int skip) {
            std::string line = stem + (dtype.empty() ? "" : " --dtype=" + dtype) + " " + first;
            for (int k = 1; k < argc; ++k) {
                if (k != skip) {
                    line += std::string(" ") + argv[k];
                }
            }
            return line;
        }

    }  // namespace arguments_detail

    // The sentence for a key the program does not know (`known` the names it takes), with the nearest ones.
    inline std::string unknown_key_sentence(const std::string& key, const std::vector<std::string>& known) {
        std::vector<std::pair<std::size_t, std::string>> near;
        for (const std::string& k : known) {
            const std::size_t d = arguments_detail::edit_distance(key, k);
            if ((d < key.size() && d <= (key.size() <= 3 ? 1 : 2)) ||
                (key.size() >= 2 && k.size() >= 2 && (k.rfind(key, 0) == 0 || key.rfind(k, 0) == 0))) {
                near.push_back({d, k});
            }
        }
        std::sort(near.begin(), near.end());
        std::string text = "the key '" + key + "' is not one this program takes";
        if (known.empty()) {
            return text + " (it takes no key=value argument)";
        }
        for (std::size_t i = 0; i < near.size() && i < 3; ++i) {
            text += (i == 0 ? " (nearest: " : ", ") + near[i].second;
        }
        return text + (near.empty() ? "" : ")");
    }

    // Splits the arguments (the numerics file already taken off by numerics_from_args) into positional arguments
    // and keys, or refuses them: false, the sentence and the usage on the error stream, and the program returns 2.
    inline bool take_arguments(int argc, char** argv, const ArgumentSpec& spec, Arguments* out) {
        using namespace arguments_detail;
        std::string dtype;
        const std::string stem = stem_of(argv[0], &dtype);
        std::string refusal;
        Arguments got;
        for (int k = 1; k < argc && refusal.empty(); ++k) {
            const std::string a = argv[k];
            std::string key;
            if (a.rfind("--", 0) == 0) {
                const std::size_t eq = a.find('=');
                const std::string name = a.substr(2, eq == std::string::npos ? std::string::npos : eq - 2);
                if (name == "numerics" && spec.numerics) {
                    refusal =
                        "--numerics= is taken only as the first argument (after --dtype=), so that it is not "
                        "ignored: " +
                        corrected_line(stem, dtype, eq == std::string::npos ? "--numerics=FILE" : a, argc, argv, k);
                } else if (name == "dtype") {
                    refusal = "--dtype= is taken by the launcher, as the first argument: " +
                              corrected_line(stem, "", eq == std::string::npos ? "--dtype=fp32" : a, argc, argv, k);
                } else if (std::find(spec.options.begin(), spec.options.end(), name) != spec.options.end()) {
                    if (eq == std::string::npos) {
                        refusal = "the option --" + name + " needs a value: --" + name + "=VALUE";
                    } else {
                        got.options[name] = a.substr(eq + 1);
                    }
                } else {
                    refusal = "an option this program does not take: " +
                              a.substr(0, eq == std::string::npos ? std::string::npos : eq);
                }
            } else if (is_key(a, &key)) {
                if (std::find(spec.keys.begin(), spec.keys.end(), key) == spec.keys.end()) {
                    refusal = unknown_key_sentence(key, spec.keys);
                } else {
                    got.given.push_back({key, a.substr(key.size() + 1)});
                    got.keys[key] = a.substr(key.size() + 1);
                }
            } else {
                got.positional.push_back(a);
                if (got.positional.size() > spec.most) {
                    refusal = "too many arguments: it takes at most " + std::to_string(spec.most) +
                              " besides the keys, and '" + a + "' is one more";
                }
            }
        }
        if (!refusal.empty()) {
            std::fprintf(stderr, "%s: %s\nusage: %s [--dtype=fp32|fp64]%s %s\n%s\n", stem.c_str(), refusal.c_str(),
                         stem.c_str(), spec.numerics ? " [--numerics=FILE]" : "", spec.usage.c_str(),
                         exit_codes_text());
            return false;
        }
        if (out != nullptr) {
            *out = got;
        }
        return true;
    }

}  // namespace bolt::setup
