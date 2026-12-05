#include "cpu/large_pages.hpp"

#ifdef _WIN32
#include <windows.h>
#endif

namespace xm::cpu {

std::string large_page_hint() {
#ifdef _WIN32
  return "to enable large pages: Local Security Policy > Local Policies > User Rights Assignment > Lock pages in "
         "memory: add your account, then sign out and in";
#else
  return "to enable large pages: sudo sysctl -w vm.nr_hugepages=1200 (1168 2 MiB pages for the dataset and cache, plus one per thread)";
#endif
}

bool enable_large_page_privilege(std::string& why) {
#ifdef _WIN32
  HANDLE token = nullptr;
  if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token)) {
    why = "cannot open the process token; " + large_page_hint();
    return false;
  }
  TOKEN_PRIVILEGES tp{};
  tp.PrivilegeCount = 1;
  tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
  bool ok = LookupPrivilegeValueA(nullptr, "SeLockMemoryPrivilege", &tp.Privileges[0].Luid) &&
            AdjustTokenPrivileges(token, FALSE, &tp, 0, nullptr, nullptr) && GetLastError() == ERROR_SUCCESS;
  CloseHandle(token);
  if (!ok) why = "this account does not hold \"Lock pages in memory\"; " + large_page_hint();
  return ok;
#else
  (void)why;
  return true;
#endif
}

}  // namespace xm::cpu
