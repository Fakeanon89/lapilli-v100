// tests/program/conv_cache_test.cpp - the conversation cache's retention policy: the shared root survives,
// the leaves rotate by least recent use.
//
// The scenarios, in the serve loop's terms (src/program/serve): checkpoints are a prefix chain - stamps[0] is
// the root, the deepest point every request so far has shared (the end of the system prompt, in practice).
// A stamp advances on creation, when a new checkpoint lands on an existing length, and when a request
// mounts through the checkpoint.
//
//   1. one conversation over its budget: the oldest leaf leaves - with fresh stamps in creation order this
//      is exactly the previous first-in-first-out behaviour;
//   2. the root survives arbitrarily many newer checkpoints however old its stamp is;
//   3. a mount advances a checkpoint's stamp and the rotation then takes a different leaf;
//   4. a one-slot budget has no room for root and leaf, so the pin is off and the oldest leaves (the
//      newest point stays, as before);
//   5. the policy is pure: the same stamps, the same victim;
//   6. a pool shared by every chain: sized by its bytes, never past what the chains can hold, and its victim the least
//      recently used checkpoint across the chains, a chain's root only when nothing else is left;
//   7. (Lapilli) the one place in RAM of a one-slot server: a chat keeps it through the titles and tags asked beside it, a
//      chat that took over gets it, a longer one is not lost to shorter ones, and prompts that never come back stop paying.
#include "basalt/program/conv_cache.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>

using basalt::program::conv_cache::eviction_victim;
using basalt::program::conv_cache::OnePlace;
using basalt::program::conv_cache::pool_checkpoints;
using basalt::program::conv_cache::pool_most;
using basalt::program::conv_cache::pool_victim;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

/// The server's side of OnePlace: the live conversation and the one in RAM, by their tokens; what a request finds there is
/// what request_restore.cpp finds (the live conversation first, then the one in RAM, else nothing).
struct OneSlot {
    struct Chat {
        std::vector<int32_t> ids;
        size_t turn = 0;
        uint64_t mix = 0;   ///< (Lapilli) the adapters it was written with
    };
    OnePlace place;
    Chat live, ram;
    int copies = 0;

    static bool starts(const Chat& c, const std::vector<int32_t>& prompt, uint64_t mix) {
        return c.turn > 0 && c.turn < prompt.size() && c.mix == mix &&
               std::equal(c.ids.begin(), c.ids.begin() + (std::ptrdiff_t) c.turn, prompt.begin());
    }
    /// A request on `prompt` that writes `reply` tokens, after a pause (`asked`) or not, (Lapilli) under the adapters `mix`;
    /// returns the tokens it read.
    size_t ask(std::vector<int32_t>& prompt, int reply = 40, bool asked = false, uint64_t mix = 0) {
        size_t read = prompt.size();
        if (starts(live, prompt, mix)) {
            read -= live.turn;
            place.goes_on();
        } else {
            const bool returns = starts(ram, prompt, mix);
            if (returns) read -= ram.turn;
            const size_t there = ram.ids.size();
            Chat back;
            if (returns) std::swap(back, ram);
            if (place.displaces(prompt.data(), prompt.size(), asked, {live.ids.data(), live.ids.size(), live.turn, live.mix}, there, returns,
                                mix)) {
                ram = live;
                ++copies;
            }
        }
        live.turn = prompt.size() - 1;
        for (int i = 0; i < reply; ++i) prompt.push_back((int32_t) (prompt.size() * 31 % 977));
        live.ids = prompt;
        live.mix = mix;
        return read;
    }
};
std::vector<int32_t> words(int32_t seed, size_t n) {
    std::vector<int32_t> v(n);
    std::iota(v.begin(), v.end(), seed * 100000);
    return v;
}
void say(std::vector<int32_t>& chat, int32_t seed, size_t n) {
    const std::vector<int32_t> more = words(seed, n);
    chat.insert(chat.end(), more.begin(), more.end());
}
}  // namespace

int run_conv_cache_test() {
    std::printf("conv_cache_test\n");
    {
        const std::vector<uint64_t> stamps = {1, 2, 3, 4, 5, 6, 7};   // chat A: root + six turns, one over
        check(eviction_victim(stamps.data(), stamps.size(), 6) == 1,
              "over budget with fresh stamps: the oldest leaf leaves (the FIFO it was)");
    }
    {
        // chat B mounts through the root long after it was created; its stamp stays ancient
        const std::vector<uint64_t> stamps = {1, 100, 101, 102, 103, 104, 105};
        const size_t v = eviction_victim(stamps.data(), stamps.size(), 6);
        check(v == 1, "the root's stale stamp never makes it the victim");
        check(v != 0, "the root - the shared prefix - is never the victim");
    }
    {
        // the same chain after mounting checkpoint 1: its stamp jumps, the rotation moves to the next leaf
        const std::vector<uint64_t> stamped = {1, 8, 3, 4, 5, 6, 7};
        check(eviction_victim(stamped.data(), stamped.size(), 6) == 2,
              "after a mount, the rotation takes the next least recently used leaf");
    }
    {
        const std::vector<uint64_t> stamps = {1, 90, 91, 92};
        check(eviction_victim(stamps.data(), stamps.size(), 2) == 1,
              "a two-slot budget keeps root + newest and drops the leaf in between");
        check(eviction_victim(stamps.data(), stamps.size(), 1) == 0,
              "a one-slot budget has no pin: the oldest leaves, the newest point stays");
    }
    {   // (Lapilli) an agent's loop: root, the user's turn, then its steps (each goes on from the live conversation)
        const std::vector<uint64_t> stamps = {1, 2, 3, 4, 5, 6, 7};
        const std::vector<uint8_t> loop = {0, 0, 1, 1, 1, 1, 1};
        check(eviction_victim(stamps.data(), stamps.size(), 6, loop.data()) == 2, "the oldest step leaves, the user's turn stays");
        const std::vector<uint8_t> chat = {0, 0, 0, 0, 0, 0, 0};
        check(eviction_victim(stamps.data(), stamps.size(), 6, chat.data()) == 1, "no step: the least recently used, as before");
        const std::vector<uint8_t> first = {0, 0, 0, 0, 0, 0, 1};
        check(eviction_victim(stamps.data(), stamps.size(), 6, first.data()) == 1, "the only step is the newest: it stays");
        const std::vector<uint8_t> all = {0, 1, 1, 1, 1, 1, 1};
        check(eviction_victim(stamps.data(), stamps.size(), 6, all.data()) == 1, "every turn goes on from the live conversation: the oldest, as before");
        const std::vector<uint64_t> used = {1, 2, 9, 4, 5, 6, 7};
        check(eviction_victim(used.data(), used.size(), 6, loop.data()) == 3, "a step a request mounted through outlives the next one");
        const std::vector<uint8_t> root = {1, 0, 0, 0, 0, 0, 0};
        check(eviction_victim(stamps.data(), stamps.size(), 6, root.data()) == 1, "the root is never the victim, step or not");
        check(eviction_victim(stamps.data(), stamps.size(), 1, loop.data()) == 0, "a one-slot budget has no pin, steps or not");
    }
    {
        const std::vector<uint64_t> stamps = {7, 3, 3, 5};
        const size_t a = eviction_victim(stamps.data(), stamps.size(), 4);
        const size_t b = eviction_victim(stamps.data(), stamps.size(), 4);
        check(a == 1 && b == 1, "ties among equally stale leaves: the earlier index, deterministically");
    }
    {
        const uint64_t mib = 1ull << 20;
        check(pool_checkpoints(4096 * mib, 128 * mib, 6, 64) == 31, "a 4 GiB pool of 128 MiB checkpoints: 32 fit, one for the save");
        check(pool_checkpoints(4096 * mib, 128 * mib, 6, 0) == 6, "one chain: never past --prompt-cache");
        check(pool_checkpoints(4096 * mib, 128 * mib, 6, 1) == 9, "one slot: the solo chain and slot 0's three, no chain set aside");
        check(pool_checkpoints(4096 * mib, 128 * mib, 6, 2) == 18, "two slots: two chains of --prompt-cache, three per slot");
        check(pool_most(6, 0) == 6 && pool_most(6, 1) == 9 && pool_most(6, 2) == 18 && pool_most(0, 1) == 0,
              "the chains' limit: more slots never hold fewer");
        check(pool_checkpoints(200 * mib, 128 * mib, 6, 8) == 0, "a pool of fewer than two checkpoints: 0");
        check(pool_checkpoints(0, 0, 6, 4) == 24, "checkpoints of no bytes: the chains' own limit");
        check(pool_checkpoints(4096 * mib, 128 * mib, 0, 4) == 0, "--prompt-cache 0: none");
    }
    {
        const std::vector<std::vector<uint64_t>> chains = {{1, 9, 12}, {}, {2, 5}, {3}};
        const auto v = pool_victim(chains);
        check(v.first == 2 && v.second == 1, "across chains: the least recently used checkpoint that is no root");
        const std::vector<std::vector<uint64_t>> roots = {{4}, {}, {2}, {3}};
        const auto r = pool_victim(roots);
        check(r.first == 2 && r.second == 0, "only roots left: the least recently used root");
        const auto e = pool_victim({{}, {}});
        check(e.first == 2, "every chain empty: none");
    }
    {   // a chat with titles, tags and suggestions asked after each answer, all on their own
        OneSlot s;
        std::vector<int32_t> chat = words(1, 3000);
        size_t again = 0;
        for (int turn = 0; turn < 5; ++turn) {
            const size_t read = s.ask(chat);
            if (turn > 0) again = std::max(again, read);
            for (int k = 0; k < 3; ++k) {
                std::vector<int32_t> side = words(100 + 10 * turn + k, 600);
                s.ask(side, 8);
            }
            say(chat, 50 + turn, 40);
        }
        check(again < 100 && s.copies == 5, "one slot: three requests beside the chat between two turns cost it nothing");
    }
    {   // prompts that have nothing to do with one another
        OneSlot s;
        for (int k = 0; k < 40; ++k) {
            std::vector<int32_t> one = words(200 + k, 1000 + (size_t) (k * 977 % 3000));
            s.ask(one);
        }
        check(s.copies == 1 + OnePlace::kBets, "one slot: prompts that never come back stop being copied");
        std::vector<int32_t> chat = words(1, 2000), side = words(2, 700);
        s.ask(chat);
        s.ask(side);
        say(chat, 3, 40);
        check(s.ask(chat) == 2080 && (s.ask(side = words(4, 700)), say(chat, 5, 40), s.ask(chat)) == 81,
              "one slot: a chat after them is read again once, then kept");
    }
    {   // a person's chats, a title asked by the program after each answer
        OneSlot s;
        const auto title = [&s](int k) { std::vector<int32_t> t = words(600 + k, 900); s.ask(t, 8); };
        std::vector<int32_t> old = words(1, 4000), chat = words(2, 1500), longer = words(3, 30000), question = words(4, 1500);
        size_t second = 0;
        for (std::vector<int32_t>* c : {&old, &chat})
            for (int turn = 0; turn < 3; ++turn) {
                const size_t read = s.ask(*c, 40, true);
                if (turn > 0) second = std::max(second, read);
                title(turn);
                say(*c, 50 + turn, 40);
            }
        check(second == 81, "one slot: a new chat's first turn takes the place of the chat before it");
        s.ask(longer, 40, true);
        title(7);
        say(longer, 60, 40);
        s.ask(longer, 40, true);
        title(8);
        s.ask(question, 40, true);
        title(9);
        say(longer, 61, 40);
        check(s.ask(longer, 40, true) == 81, "one slot: a short question in between does not cost a chat many times longer");
    }
    {   // a person who asks each question in a new chat
        OneSlot s;
        for (int k = 0; k < 20; ++k) {
            std::vector<int32_t> one = words(300 + k, 1500), side = words(400 + k, 900);
            s.ask(one, 40, true);
            s.ask(side, 8);
        }
        check(s.copies == 1 + OnePlace::kBets, "one slot: questions that never go on stop being copied");
    }
    {   // a long chat left for another one
        OneSlot s;
        std::vector<int32_t> old = words(1, 20000), side = words(2, 700);
        s.ask(old);
        say(old, 3, 40);
        s.ask(old);
        s.ask(side);
        std::vector<int32_t> chat = words(4, 1500);
        std::vector<size_t> read;
        for (int turn = 0; turn < 4; ++turn) {
            read.push_back(s.ask(chat));
            s.ask(side = words(10 + turn, 700));
            say(chat, 20 + turn, 40);
        }
        check(read[1] == 1580 && read[2] == 81 && read[3] == 81, "one slot: a chat that comes back first takes the place of the old one");
    }
    {   // an agent, then two helpers of several steps each, one after the other, before its next step
        OneSlot s;
        std::vector<int32_t> agent = words(1, 20000);
        s.ask(agent);
        say(agent, 2, 40);
        s.ask(agent);
        for (int h = 0; h < 2; ++h) {
            std::vector<int32_t> helper = words(10 + h, 3000);
            for (int step = 0; step < 3; ++step) {
                s.ask(helper);
                say(helper, 20 + 10 * h + step, 4000);
            }
        }
        say(agent, 3, 40);
        check(s.ask(agent) == 81, "one slot: an agent is not lost to its helpers, shorter and never come back to");
    }
    {   // three programs by turns, one of them much longer
        OneSlot s;
        std::vector<int32_t> chat[3] = {words(1, 12000), words(2, 4000), words(3, 4000)};
        size_t longest = 0;
        for (int turn = 0; turn < 5; ++turn)
            for (int k = 0; k < 3; ++k) {
                const size_t read = s.ask(chat[k]);
                if (turn > 0 && k == 0) longest = std::max(longest, read);
                say(chat[k], 100 + 10 * turn + k, 40);
            }
        check(longest == 81, "one slot: of three by turns, the one that costs most to read again is kept");
    }
    {   // two people, by turns
        OneSlot s;
        std::vector<int32_t> a = words(1, 1500), b = words(2, 1500);
        std::vector<size_t> read;
        for (int turn = 0; turn < 4; ++turn) {
            read.push_back(s.ask(a));
            read.push_back(s.ask(b));
            say(a, 10 + turn, 40);
            say(b, 20 + turn, 40);
        }
        check(read[2] == 81 && read[3] == 1580 && read[4] == 81 && read[5] == 81 && read[6] == 81 && read[7] == 81,
              "one slot: two chats by turns are both kept from the third round on");
    }
    {
        OneSlot s;
        std::vector<int32_t> small = words(1, 300), side = words(2, 300);
        s.ask(small);
        s.ask(side);
        say(small, 3, 40);
        s.ask(small);
        check(s.copies == 0, "one slot: a short conversation is read again, as quick as its copies");
        OnePlace none;
        check(!none.displaces(small.data(), small.size(), true, {nullptr, 0, 0}, 0, false), "one slot: nothing live, nothing to keep");
    }
    {
        // (Lapilli) the same tokens under another mix of adapters are another conversation: once the bets are spent on prompts
        // that never came back, the last one's tokens asked under an adapter do not count as its return (no bets again, no copy)
        OneSlot s;
        std::vector<std::vector<int32_t>> c;
        for (int i = 0; i < 6; ++i) c.push_back(words(30 + i, 600 + 40 * (size_t) i));
        for (auto& x : c) s.ask(x);
        const int spent = s.copies;
        std::vector<int32_t> other = c[4];
        say(other, 40, 30);
        s.ask(other, 40, false, 0x5EEDull);
        check(spent == 1 + OnePlace::kBets && s.copies == spent, "one slot: a conversation under another mix is not its return");
        std::vector<int32_t> back = c[4];
        say(back, 41, 30);
        s.ask(back);
        check(s.copies == spent + 1, "one slot: under its own mix it is a return: the bets come back");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}
