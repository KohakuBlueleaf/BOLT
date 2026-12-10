// The callbacks of a unified cell (docs/implementation.md 5.1): its private items, by
// name. Each declares when it runs, what it takes and which named products it makes;
// the back end calls by the declaration and knows no content.
#pragma once

#include <functional>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/unified/entries.hpp"
#include "bolt/unified/field_part.hpp"

namespace bolt {

    // When a callback runs: once before the solve, inside the solve's loop, once after
    // it.
    enum class CallbackWhen { BEFORE_SOLVE, IN_LOOP, AFTER_SOLVE };

    // What a callback takes of the cell's vectors.
    enum class CallbackTakes {
        OUT_FIELD,
        IN_FIELD,
        PRIVATE_SOLUTIONS,
        RIGHT_HAND_SIDES
    };

    // A view of the cell's vectors for one callback: what it declared it takes is
    // filled, the rest is empty; its products are written to `products` under its
    // declared names.
    struct CellVectors {
        // The cell's out-field and in-field, by entry.
        std::span<const Colour> out_field, in_field;
        // By private set: its solution and its right-hand side.
        std::vector<std::span<const Colour>> private_solutions, right_hand_sides;
        // The named products of the cell: a vector of colours a name.
        std::map<std::string, std::vector<Colour>>* products = nullptr;
    };

    struct Callback {
        // When it runs.
        CallbackWhen when = CallbackWhen::AFTER_SOLVE;
        // What it takes.
        std::vector<CallbackTakes> takes;
        // The names of the products it makes (the read looks them up by name).
        std::vector<std::string> products;
        // The item itself.
        std::function<void(CellVectors&)> run;
    };

    struct Callbacks {
        // The reserved name of the callback that expresses the field part on the
        // entries.
        static constexpr const char* EXPRESS_NAME = "express";

        // The private items by name (never EXPRESS_NAME).
        std::map<std::string, Callback> items;
        // `express`: the field part on the entries the assembly gave (empty: the
        // framework's builder, or the cell is only a table).
        std::function<FieldPart(const CellEntries&)> express;

        // Adds an item; throws std::invalid_argument for the reserved name or a name
        // taken.
        void add(const std::string& name, Callback callback) {
            if (name == EXPRESS_NAME) {
                throw std::invalid_argument("callback name 'express' is reserved");
            }
            if (!items.emplace(name, std::move(callback)).second) {
                throw std::invalid_argument("callback '" + name + "' is already there");
            }
        }
    };

}  // namespace bolt
