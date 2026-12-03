// SPRK conduction decision table (ZarMod).
//
// Replaces the two big per-neighbour switch statements in Element_SPRK_update
// (sender switch + receiver switch) with a single O(1) table lookup.
//
// The activation switch above the table site (SWCH/NICH/SICN/JUNC/SPRK/PUMP/
// LCRY/PPIP/NTCT/EMP side effects) is intentionally left untouched: it has
// side effects and must keep running. The table only encodes the *static*
// part of the sender+receiver conduction rules:
//
//   0 = No  - definitely does not conduct (was `continue`)
//   1 = Yes - definitely conducts (was `goto conduct`)
//   2 = Dynamic - needs runtime temp/pv/tmp check (handled by
//       SprkDynamicConduct in SPRK.cpp, mirroring the original conditions)
//
// Receiver==JUNC never reaches the table with a different outcome: the
// activation switch above already filtered it, and the default branch means
// "conduct". Sender==JUNC is pre-filtered inline (same positional expression
// as the original) before the lookup.
//
// Prerequisite: PT_* element macros must be visible at the point of inclusion
// (SPRK.cpp gets them via ElementCommon.h; the self-test via generated
// ElementNumbers.h with ELEMENT_NUMBERS_ENUMERATE).
#ifndef SPRK_CONDUCT_H
#define SPRK_CONDUCT_H

#include <cstdint>

namespace SPRKConduct {

enum Verdict : int8_t { No = 0, Yes = 1, Dynamic = 2 };

// Static part of the *sender* switch. -1 = defer to receiver rules.
constexpr int SenderRule(int s, int r)
{
    switch (s)
    {
    case PT_INST:
        return (r == PT_SICN || r == PT_NSCN) ? 1 : 0;
    case PT_SWCH:
        return (r == PT_PSCN || r == PT_NSCN || r == PT_WATR || r == PT_SLTW ||
                r == PT_NTCT || r == PT_PTCT || r == PT_INWR) ? 0 : -1;
    case PT_ETRD:
        return (r == PT_METL || r == PT_BMTL || r == PT_BRMT || r == PT_LRBD ||
                r == PT_RBDM || r == PT_PSCN || r == PT_NSCN) ? 1 : 0;
    case PT_NTCT:
        if (r == PT_SICN || r == PT_PSCN) return 1;
        if (r == PT_NSCN) return 2; // sender temp > 373
        return 0;
    case PT_PTCT:
        if (r == PT_SICN || r == PT_PSCN) return 1;
        if (r == PT_NSCN) return 2; // sender temp < 373
        return 0;
    case PT_INWR:
        return (r == PT_SICN || r == PT_NSCN || r == PT_PSCN) ? 1 : 0;
    case PT_LEAD:
        return (r == PT_SICN || r == PT_PSCN) ? 1 : 0;
    case PT_JUNC:
        return -1; // positional prefilter runs inline first
    case PT_IRDM:
        return (r == PT_PSCN) ? 0 : -1;
    default:
        return -1; // defer to receiver rules
    }
}

// Static part of the *receiver* switch.
constexpr int ReceiverRule(int s, int r)
{
    switch (r)
    {
    case PT_QRTZ:
        return (s == PT_SICN || s == PT_NSCN || s == PT_METL ||
                s == PT_PSCN || s == PT_QRTZ) ? 2 : 0;
    case PT_NTCT:
        if (s == PT_SICN || s == PT_NSCN) return 1;
        if (s == PT_PSCN) return 2; // receiver temp > 373
        return 0;
    case PT_PTCT:
        if (s == PT_SICN || s == PT_NSCN) return 1;
        if (s == PT_PSCN) return 2; // receiver temp < 373
        return 0;
    case PT_INWR:
        return (s == PT_SICN || s == PT_NSCN || s == PT_PSCN) ? 1 : 0;
    case PT_INST:
        return (s == PT_SICN || s == PT_PSCN) ? 1 : 0;
    case PT_NBLE:
        return 2; // !(spark tmp & 1)
    case PT_PSCN:
        return (s != PT_NSCN) ? 1 : 0;
    case PT_LEAD:
        return (s != PT_PSCN) ? 1 : 0;
    default:
        return 1; // original `break` falls through to conduct site
    }
}

constexpr int8_t Query(int sender, int receiver)
{
    int a = SenderRule(sender, receiver);
    if (a == 0)
        return Verdict::No;
    if (a == 1)
        // Sender approves unconditionally; the original `goto conduct`
        // skipped the receiver switch entirely.
        return Verdict::Yes;
    if (a == 2)
        return Verdict::Dynamic;
    // Sender defers: consult the receiver rules.
    int b = ReceiverRule(sender, receiver);
    if (b == 0)
        return Verdict::No;
    if (b == 1)
        return Verdict::Yes;
    return Verdict::Dynamic;
}

} // namespace SPRKConduct

#endif
