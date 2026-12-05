// Large pages for the RandomX dataset. X-Miner never changes system policy: on Windows it only enables the
// "Lock pages in memory" privilege on its own process token, which works only if the account already holds it.
#pragma once

#include <string>

namespace xm::cpu {

// True if large pages may work. False with `why` = what the user can do about it.
bool enable_large_page_privilege(std::string& why);

// How to make large pages available on this OS (shown when an allocation in large pages fails).
std::string large_page_hint();

}  // namespace xm::cpu
